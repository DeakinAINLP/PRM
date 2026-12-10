"""Sample a shared medical candidate pool and record strict option-letter correctness."""

from device import resolve_device

from answers import strict_option_match
from record_io import repair_trailing_newline

import argparse
import json
import logging
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import List, Dict, Optional

from trajectory import (
    parse_trajectory,
    extract_answer,
    BON_SYSTEM_PROMPT,
    BON_TRAJECTORY_PROMPT,
)

def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(name)s] %(message)s")
logger = logging.getLogger(__name__)

class VLLMBackend:
    def __init__(self, model_path: str, dtype: str = "bfloat16",
                 max_model_len: int = 2048, gpu_memory_utilization: float = 0.85):
        try:
            from vllm import LLM, SamplingParams
        except ImportError as e:
            raise ImportError(
                "vLLM not available. Install with:\n"
                "  pip install vllm                # CUDA\n"
                "  pip install vllm-ascend         # Ascend NPU\n"
                f"Original error: {e}"
            )
        from transformers import AutoTokenizer
        logger.info(f"[vLLM] Loading {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.llm = LLM(
            model=model_path,
            dtype=dtype,
            max_model_len=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            trust_remote_code=False,
        )
        self.SamplingParams = SamplingParams
        logger.info(f"[vLLM] Model loaded.")

    def format_prompt(self, full_question: str) -> str:
        """Build chat-template prompt for Llama-3.1."""
        user_msg = BON_TRAJECTORY_PROMPT.format(question=full_question)
        messages = [
            {"role": "system", "content": BON_SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )

    def generate(self, questions: List[Dict], n_samples: int,
                 temperature: float, max_tokens: int) -> List[List[str]]:
        """Generate n_samples trajectories for each question (continuous batching).

        Returns list-of-list: results[i][j] = j-th sample for i-th question.
        """
        sampling_params = self.SamplingParams(
            n=n_samples, temperature=temperature, max_tokens=max_tokens,
            top_p=0.95,
        )
        prompts = [self.format_prompt(q["full_question"]) for q in questions]
        outputs = self.llm.generate(prompts, sampling_params, use_tqdm=True)

        return [[o.text for o in out.outputs] for out in outputs]

class HFBackend:
    def __init__(self, model_path: str, dtype: str = "bfloat16", device: str = "auto"):
        import torch
        try:
            import torch_npu
        except ImportError:
            pass
        from transformers import AutoTokenizer, AutoModelForCausalLM
        logger.info(f"[HF] Loading {model_path} ...")
        device = resolve_device(torch, device)
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        torch_dtype = torch.bfloat16 if dtype == "bfloat16" else torch.float16
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=torch_dtype, trust_remote_code=False,
        ).to(device).eval()
        self.torch = torch
        logger.info(f"[HF] Model loaded on {device}.")

    def format_prompt(self, full_question: str) -> str:
        user_msg = BON_TRAJECTORY_PROMPT.format(question=full_question)
        messages = [
            {"role": "system", "content": BON_SYSTEM_PROMPT},
            {"role": "user",   "content": user_msg},
        ]
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )

    def generate(self, questions: List[Dict], n_samples: int,
                 temperature: float, max_tokens: int) -> List[List[str]]:
        results = []
        for q in questions:
            prompt = self.format_prompt(q["full_question"])
            ids = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            with self.torch.no_grad():
                out = self.model.generate(
                    **ids,
                    max_new_tokens=max_tokens,
                    do_sample=True,
                    temperature=temperature,
                    top_p=0.95,
                    num_return_sequences=n_samples,
                    pad_token_id=self.tokenizer.pad_token_id,
                )

            prompt_len = ids["input_ids"].shape[1]
            decoded = [
                self.tokenizer.decode(out[i, prompt_len:], skip_special_tokens=True)
                for i in range(out.shape[0])
            ]
            results.append(decoded)
        return results

def normalize_question(item: Dict, row_index: Optional[int] = None) -> Dict:
    qid = item.get("question_id")
    if "question_id" not in item and "answer_idx" in item and isinstance(item.get("options"), dict):
        qid = row_index
    if type(qid) is not int:
        raise ValueError("Set an integer question_id matching the split before generating candidates")
    options = item.get("options")
    if isinstance(options, dict):
        letters = list("ABCDE"[:len(options)])
        if set(options) != set(letters):
            raise ValueError(f"Question {qid}: expected consecutive option letters starting at A")
        options = [options[letter] for letter in letters]
    if (not isinstance(options, list) or not 2 <= len(options) <= 5
            or not all(isinstance(text, str) and text.strip() for text in options)):
        raise ValueError(f"Question {qid}: expected 2 to 5 nonempty answer options")
    gold = item.get("answer_idx", item.get("answer"))
    if not isinstance(gold, str) or gold.strip().upper() not in list("ABCDE"[:len(options)]):
        raise ValueError(f"Question {qid}: expected a gold option letter in answer_idx or answer")
    if not isinstance(item.get("question"), str) or not item["question"].strip():
        raise ValueError(f"Question {qid}: empty question text")
    return dict(item, question_id=qid, options=options, answer=gold.strip().upper())


def build_full_question(item: Dict) -> str:
    options = item.get("options", [])
    q = item.get("question", "")
    if options:
        return q + "\n\nOptions:\n" + "\n".join(
            f"  {chr(65+j)}. {o}" for j, o in enumerate(options)
        )
    return q

def process_outputs_into_records(items: List[Dict], generations: List[List[str]],
                                  gen_time_s: float) -> List[Dict]:
    """Combine raw generations into per-question records with vote/oracle."""
    records = []
    for item, raw_trajs in zip(items, generations):
        question_id = item.get("question_id")
        options = item.get("options", [])
        gt_answer = item.get("answer", "")
        trajectories = []
        for idx, raw in enumerate(raw_trajs):
            steps = parse_trajectory(raw)
            extracted = extract_answer(raw)
            is_correct = strict_option_match(extracted, gt_answer)
            trajectories.append({
                "traj_idx": idx, "raw": raw,
                "n_steps": len(steps), "steps": steps,
                "extracted_answer": extracted, "is_correct": is_correct,
            })
        extracted_answers = [t["extracted_answer"] for t in trajectories if t["extracted_answer"]]
        vote_pred = Counter(extracted_answers).most_common(1)[0][0] if extracted_answers else None
        vote_correct = strict_option_match(vote_pred, gt_answer)
        oracle_correct = any(t["is_correct"] for t in trajectories)
        records.append({
            "question_id": question_id,
            "question": item.get("question", ""),
            "options": options,
            "gt_answer": gt_answer,
            "full_question": build_full_question(item),
            "related_docs": item.get("related_docs", []),
            "trajectories": trajectories,
            "vote": {"prediction": vote_pred, "is_correct": vote_correct,
                     "n_voters": len(extracted_answers)},
            "oracle": {"is_correct": oracle_correct},
            "n_samples_actual": len(trajectories),
            "gen_time_s": gen_time_s / max(1, len(items)),
        })
    return records

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    parser.add_argument("--model_path", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--test_path", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--n_samples", type=int, default=32)
    parser.add_argument("--n_questions", type=int, default=0,
                        help="0 = all from q_start. Otherwise window size from q_start.")
    parser.add_argument("--q_start", type=int, default=0,
                        help="Start question index (for sharding a long run across NPUs).")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--max_model_len", type=int, default=2048)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.85,
                        help="vLLM only; share of NPU/GPU memory to use.")
    parser.add_argument("--device", default="auto", help="HF backend only.")
    parser.add_argument("--batch_questions", type=int, default=64,
                        help="vLLM: batch this many questions per generate() call. "
                             "Each call samples n_samples per question. Tune for memory.")
    parser.add_argument("--resume", action="store_true",
                        help="If output exists, skip already-generated question_ids.")
    args = parser.parse_args()

    logger.info(f"Loading test data from {args.test_path}")
    test_data = [normalize_question(row, i) for i, row in enumerate(read_jsonl(args.test_path))]
    if len({row["question_id"] for row in test_data}) != len(test_data):
        parser.error("duplicate question_id in the input pool")
    if min(args.batch_questions, args.n_samples) < 1 or min(args.q_start, args.n_questions) < 0:
        parser.error("batch size and sample count must be positive; question windows must be nonnegative")
    if args.q_start > 0 or args.n_questions > 0:
        end = args.q_start + args.n_questions if args.n_questions > 0 else len(test_data)
        test_data = test_data[args.q_start:end]
        logger.info(f"  Shard window: questions[{args.q_start}:{end}]")
    logger.info(f"  {len(test_data)} questions to generate ({args.n_samples} traj each = "
                f"{len(test_data) * args.n_samples} total trajectories)")

    os.makedirs(args.output_dir, exist_ok=True)
    out_path = os.path.join(args.output_dir, "bon_trajectories.jsonl")

    done_qids = set()
    if args.resume and os.path.exists(out_path):
        repair_trailing_newline(out_path)
        with open(out_path, "r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                qid = row["question_id"]
                if qid in done_qids or len(row["trajectories"]) != args.n_samples:
                    raise ValueError(f"Question {qid}: duplicate or incomplete candidate record")
                done_qids.add(qid)
        logger.info(f"  Resume: {len(done_qids)} already done; "
                    f"{sum(q['question_id'] not in done_qids for q in test_data)} remaining.")

    todo = [q for q in test_data if q.get("question_id") not in done_qids]
    if not todo:
        logger.info("Nothing to do; all questions already done.")
        return

    for q in todo:
        q["full_question"] = build_full_question(q)

    if args.backend == "vllm":
        backend = VLLMBackend(
            args.model_path, dtype="bfloat16",
            max_model_len=args.max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
        )
    else:
        backend = HFBackend(args.model_path, dtype="bfloat16", device=args.device)

    open_mode = "a" if args.resume and os.path.exists(out_path) else "w"
    total_start = time.time()
    n_processed = 0
    with open(out_path, open_mode, encoding="utf-8") as fout:
        for i in range(0, len(todo), args.batch_questions):
            batch = todo[i:i + args.batch_questions]
            t0 = time.time()
            generations = backend.generate(
                batch, n_samples=args.n_samples,
                temperature=args.temperature, max_tokens=args.max_tokens,
            )
            if len(generations) != len(batch) or any(len(candidates) != args.n_samples for candidates in generations):
                raise ValueError("Generator returned an incomplete batch of candidates")
            gen_time = time.time() - t0
            records = process_outputs_into_records(batch, generations, gen_time)
            for r in records:
                fout.write(json.dumps(r, ensure_ascii=False) + "\n")
            fout.flush()
            n_processed += len(batch)
            elapsed = time.time() - total_start
            eta = elapsed / max(1, n_processed) * (len(todo) - n_processed)
            n_correct_vote = sum(1 for r in records if r["vote"]["is_correct"])
            n_correct_oracle = sum(1 for r in records if r["oracle"]["is_correct"])
            logger.info(
                f"  [{n_processed}/{len(todo)}] batch={len(batch)} took={gen_time:.1f}s | "
                f"batch vote={n_correct_vote}/{len(batch)} oracle={n_correct_oracle}/{len(batch)} | "
                f"elapsed={elapsed/60:.1f}min  ETA={eta/60:.1f}min"
            )

    total_time = time.time() - total_start
    logger.info(f"\n✓ Done. Total time: {total_time/60:.1f}min for {n_processed} questions")
    logger.info(f"  Output: {out_path}")

    vote_correct = 0; oracle_correct = 0; n_total = 0
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            n_total += 1
            if r["vote"]["is_correct"]: vote_correct += 1
            if r["oracle"]["is_correct"]: oracle_correct += 1
    logger.info(f"\nFinal stats over {n_total} questions:")
    logger.info(f"  Vote@{args.n_samples}:   {vote_correct}/{n_total} = {100*vote_correct/n_total:.1f}%")
    logger.info(f"  Oracle@{args.n_samples}: {oracle_correct}/{n_total} = {100*oracle_correct/n_total:.1f}%")

if __name__ == "__main__":
    main()
