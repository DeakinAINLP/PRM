"""Frozen math policy and PRMs: native chat templates, scoring and hidden features."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import random
from pathlib import Path

SYSTEM_PROMPT = "Please reason step by step, and put your final answer within \\boxed{}."
GRANITE_QUESTION = "Is this response correct so far (Y/N)?"
GRANITE_TEMPLATE_DATE = "2026-10-29"
QWEN_STEP_TOKEN = "<extra_0>"
QWEN_CONTEXT = 4096
GENERATION_RESERVE = 256
HIDDEN_WIDTH = {"qwen_prm": 3584, "granite_prm": 4096}



class RuntimeContractError(RuntimeError):
    """Abort the question without dropping, replacing, or truncating candidates."""


def _granite_strftime_now(format_string):
    """Freeze the published template's date callback, retaining its other text.

    Transformers passes template kwargs into Jinja's render context, where this
    callable overrides its wall-clock global without editing the model template.
    """
    fixed_date = dt.datetime.fromisoformat(GRANITE_TEMPLATE_DATE).replace(tzinfo=dt.timezone.utc)
    return fixed_date.strftime(format_string)


def _require_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise RuntimeContractError(f"{name} must be nonempty text")
    return value


def split_steps(text):
    """Split only at literal double newlines; never rewrite mathematical text.

    The original text remains in the candidate. Empty whitespace-only separator
    fragments are not semantic steps; all nonempty fragments are retained as-is.
    """
    _require_text(text, "candidate text")
    steps = [part for part in text.split("\n\n") if part.strip()]
    if not steps:
        raise RuntimeContractError("candidate has no nonempty reasoning step")
    return steps


def _candidate_steps(candidate):
    if isinstance(candidate, str):
        return split_steps(candidate)
    if not isinstance(candidate, dict):
        raise RuntimeContractError("candidate must be text or a dictionary")
    steps = split_steps(candidate.get("text"))
    if candidate.get("steps") != steps:
        raise RuntimeContractError("stored steps differ from frozen text segmentation")
    return steps


def _encode(tokenizer, text):
    ids = tokenizer.encode(text, add_special_tokens=False, truncation=False)
    if not isinstance(ids, list) or not ids or any(not isinstance(i, int) for i in ids):
        raise RuntimeContractError("tokenizer did not return a nonempty integer list")
    return ids


def tokenize_candidate(tokenizer, head, problem, candidate, max_tokens=None):
    """CPU-only native templating; returns IDs and exact reward logit positions."""
    _require_text(problem, "problem")
    steps = _candidate_steps(candidate)
    if head == "qwen_prm":
        if QWEN_STEP_TOKEN in problem or any(QWEN_STEP_TOKEN in step for step in steps):
            raise RuntimeContractError("raw text contains the reserved Qwen step token")
        sep_ids = _encode(tokenizer, QWEN_STEP_TOKEN)
        if len(sep_ids) != 1:
            raise RuntimeContractError("Qwen step boundary is not one token")
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": problem},
            {"role": "assistant", "content": QWEN_STEP_TOKEN.join(steps) + QWEN_STEP_TOKEN},
        ]
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        ids = _encode(tokenizer, rendered)
        positions = [i for i, token_id in enumerate(ids) if token_id == sep_ids[0]]
        limit = min(QWEN_CONTEXT, int(max_tokens or QWEN_CONTEXT))
        target_id = 1  # Positive class, not a vocabulary token.
    elif head == "granite_prm":
        reserved = ("<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>")
        if any(token in problem or any(token in step for step in steps) for token in reserved):
            raise RuntimeContractError("raw text contains a reserved Granite role token")
        y_ids = _encode(tokenizer, "Y")
        if len(y_ids) != 1:
            raise RuntimeContractError("Granite positive label Y is not one token")
        target_id = y_ids[0]
        messages = []
        for i, step in enumerate(steps):
            prefix = problem + " " if i == 0 else ""
            messages.extend([
                {"role": "user", "content": prefix + step + " " + GRANITE_QUESTION},
                {"role": "assistant", "content": "Y"},
            ])
        rendered = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False,
            strftime_now=_granite_strftime_now,
        )
        ids = _encode(tokenizer, rendered)
        pattern = _encode(tokenizer, "<|start_of_role|>assistant<|end_of_role|>Y<|end_of_text|>")
        label_offsets = [i for i, token_id in enumerate(pattern) if token_id == target_id]
        if len(label_offsets) != 1 or label_offsets[0] == 0:
            raise RuntimeContractError("Granite native assistant label pattern is ambiguous")
        label_offset = label_offsets[0]
        positions = [
            i + label_offset - 1
            for i in range(len(ids) - len(pattern) + 1)
            if ids[i:i + len(pattern)] == pattern
        ]
        # An explicit caller limit is enforced. In scoring it is always the
        # actual model config limit, not the tokenizer's potentially sentinel max.
        limit = int(max_tokens) if max_tokens is not None else None
    else:
        raise RuntimeContractError(f"unregistered scoring head: {head}")
    if len(positions) != len(steps):
        raise RuntimeContractError(
            f"{head}: expected {len(steps)} native reward positions, found {len(positions)}"
        )
    if limit is not None and len(ids) > limit:
        raise RuntimeContractError(f"{head}: {len(ids)} tokens exceeds limit {limit}; no truncation")
    return {"input_ids": ids, "positions": positions, "target_id": target_id,
            "token_count": len(ids), "step_count": len(steps)}


def _strict_loading(info, allowed_unexpected=()):
    missing = info.get("missing_keys", [])
    mismatched = info.get("mismatched_keys", [])
    errors = info.get("error_msgs", [])
    unexpected = set(info.get("unexpected_keys", [])) - set(allowed_unexpected)
    if missing or mismatched or errors or unexpected:
        raise RuntimeContractError(
            "checkpoint loading mismatch: " + json.dumps({
                "missing": missing, "mismatched": mismatched,
                "unexpected": sorted(unexpected), "errors": errors,
            }, default=str)
        )


def _native_qwen_prm_class():
    import torch
    from transformers.models.qwen2.modeling_qwen2 import Qwen2Model, Qwen2PreTrainedModel
    from transformers.modeling_outputs import TokenClassifierOutput

    class NativeQwenProcessRewardModel(Qwen2PreTrainedModel):
        def __init__(self, config):
            super().__init__(config)
            self.model = Qwen2Model(config)
            self.score = torch.nn.Sequential(
                torch.nn.Linear(config.hidden_size, config.hidden_size),
                torch.nn.ReLU(), torch.nn.Linear(config.hidden_size, 2),
            )
            self.post_init()

        def get_input_embeddings(self):
            return self.model.embed_tokens

        def set_input_embeddings(self, embeddings):
            self.model.embed_tokens = embeddings

        def forward(self, input_ids=None, attention_mask=None, **kwargs):
            output = self.model(input_ids=input_ids, attention_mask=attention_mask,
                                use_cache=False, return_dict=True)
            return TokenClassifierOutput(logits=self.score(output.last_hidden_state))

    return NativeQwenProcessRewardModel


def load_generator(path, device="npu:0", attn_implementation="sdpa"):
    path = Path(path)
    torch = torch_for(device)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    model, info = AutoModelForCausalLM.from_pretrained(
        path, local_files_only=True, trust_remote_code=False,
        dtype=torch.bfloat16 if device != "cpu" else torch.float32,
        device_map={"": device}, attn_implementation=attn_implementation,
        output_loading_info=True,
    )
    _strict_loading(info)
    if getattr(model.config, "model_type", None) != "qwen2":
        raise RuntimeContractError("generator must be the frozen Qwen2 architecture")
    model.eval().requires_grad_(False)
    return model, tokenizer


def load_scorer(head, path, device="npu:0", attn_implementation="sdpa"):
    if head not in ("qwen_prm", "granite_prm"):
        raise RuntimeContractError(f"unregistered scoring head: {head}")
    path = Path(path)
    torch = torch_for(device)
    from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    kwargs = dict(local_files_only=True, dtype=torch.bfloat16 if device != "cpu" else torch.float32,
                  device_map={"": device}, attn_implementation=attn_implementation,
                  output_loading_info=True)
    if head == "qwen_prm":
        config_data = json.loads((path / "config.json").read_text())
        if config_data.get("model_type") != "qwen2" or config_data.get("max_position_embeddings") != 4096:
            raise RuntimeContractError("Qwen PRM config identity differs from expected architecture/context")
        config_data.pop("auto_map", None)
        config_data.pop("architectures", None)
        config = Qwen2Config.from_dict(config_data)
        model, info = _native_qwen_prm_class().from_pretrained(path, config=config, **kwargs)
        _strict_loading(info, allowed_unexpected=("lm_head.weight",))
    else:
        model, info = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=False, **kwargs)
        _strict_loading(info)
        if getattr(model.config, "model_type", None) != "granite":
            raise RuntimeContractError("Granite PRM config does not describe a Granite model")
    model.eval().requires_grad_(False)
    return model, tokenizer


def generate_question(model, tokenizer, problem, seed, n=16, max_new_tokens=2048,
                      temperature=0.7, top_p=0.95, top_k=0):
    """One fixed sampling call per question; preserve all N outputs, including length stops."""
    _require_text(problem, "problem")
    if not isinstance(seed, int) or seed < 0 or seed >= 2**63:
        raise RuntimeContractError("seed must be an integer in [0, 2**63)")
    if n < 1 or max_new_tokens < 1 or temperature <= 0 or not 0 < top_p <= 1 or top_k < 0:
        raise RuntimeContractError("invalid generation budget or sampling configuration")
    import torch
    random.seed(seed)
    torch.manual_seed(seed)
    if model.device.type == "npu":
        torch.npu.manual_seed_all(seed)
    prompt = tokenizer.apply_chat_template([
        {"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": problem},
    ], tokenize=False, add_generation_prompt=True)
    ids = _encode(tokenizer, prompt)
    if len(ids) + max_new_tokens + GENERATION_RESERVE > QWEN_CONTEXT:
        raise RuntimeContractError("generation prompt plus fixed budget and template reserve exceeds 4096")
    inputs = torch.tensor([ids], dtype=torch.long, device=model.device)
    eos = model.generation_config.eos_token_id
    eos_ids = [eos] if isinstance(eos, int) else list(eos or [])
    if not eos_ids:
        raise RuntimeContractError("generator lacks an explicit EOS token")
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_ids[0]
    with torch.inference_mode():
        output = model.generate(
            input_ids=inputs, attention_mask=torch.ones_like(inputs),
            do_sample=True, num_return_sequences=n, num_beams=1,
            max_new_tokens=max_new_tokens, temperature=temperature,
            top_p=top_p, top_k=top_k, eos_token_id=eos_ids, pad_token_id=pad_id,
            use_cache=True, return_dict_in_generate=False,
        )
    rows = output[:, len(ids):].detach().cpu().tolist()
    if len(rows) != n:
        raise RuntimeContractError(f"generator returned {len(rows)} of {n} candidates")
    candidates = []
    for candidate_id, row in enumerate(rows):
        stop = next((i for i, token in enumerate(row) if token in eos_ids), None)
        if stop is None:
            if len(row) != max_new_tokens:
                raise RuntimeContractError("generation stopped without EOS before the fixed token budget")
            emitted, reason, token_count = row, "length", len(row)
        else:
            emitted, reason, token_count = row[:stop], "eos", stop + 1
            if any(token not in set(eos_ids + [pad_id]) for token in row[stop + 1:]):
                raise RuntimeContractError("non-padding output appeared after EOS")
        text = tokenizer.decode(emitted, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        candidates.append({
            "candidate_id": candidate_id, "text": text, "steps": split_steps(text),
            "finish_reason": reason, "generated_tokens": token_count,
            "generated_token_ids": emitted, "prompt_tokens": len(ids), "sampling_seed": seed,
        })
    del output, inputs
    return candidates


def torch_for(device):
    import torch
    if device.startswith("npu"):
        import torch_npu  # registers the Ascend device with PyTorch
        if not torch.npu.is_available():
            raise RuntimeContractError("The requested Ascend device is unavailable")
        torch.npu.set_device(device)
    elif device.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeContractError("The requested CUDA device is unavailable")
    elif device != "cpu":
        raise RuntimeContractError(f"Unsupported device: {device}")
    return torch


def question_seed(split, question_id):
    digest = hashlib.sha256(f"20261029\0{split}\0{question_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % (2**31)


def score_candidate(model, tokenizer, head, problem, text):
    """Read a probability and a last-layer hidden vector at each reward position."""
    import torch

    item = tokenize_candidate(tokenizer, head, problem, text, model.config.max_position_embeddings)
    captured = []

    def capture(module, args, output):
        last = output.last_hidden_state if hasattr(output, "last_hidden_state") else output[0]
        captured.append(last[0, item["positions"], :].detach().cpu())

    handle = model.model.register_forward_hook(capture)
    try:
        with torch.inference_mode():
            ids = torch.tensor([item["input_ids"]], device=model.device)
            logits = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
            scores = logits[0, item["positions"], :].float().softmax(-1)[:, item["target_id"]]
            if len(captured) != 1 or captured[0].shape != (item["step_count"], HIDDEN_WIDTH[head]):
                raise ValueError("The backbone did not expose one hidden vector per step")
            if not torch.isfinite(scores).all() or not torch.isfinite(captured[0]).all():
                raise ValueError("Nonfinite rewards or features")
            bits = captured[0].to(torch.bfloat16).contiguous().view(torch.uint16).numpy().copy()
            return scores.cpu().numpy(), bits
    finally:
        handle.remove()
