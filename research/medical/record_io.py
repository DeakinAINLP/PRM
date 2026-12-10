"""Question-level JSON Lines journals for interrupted scoring runs."""

import json
import os


def repair_trailing_newline(path):
    """Preserve a complete last object or discard an interrupted final write."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as fh:
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) == b"\n":
            return
        pos = fh.tell()
        while pos > 0:
            step = min(65536, pos)
            pos -= step
            fh.seek(pos)
            newline = fh.read(step).rfind(b"\n")
            if newline != -1:
                pos += newline + 1
                break
        fh.seek(pos)
        last = fh.read()
        try:
            json.loads(last)
        except (ValueError, UnicodeDecodeError):
            fh.truncate(pos)
        else:
            fh.write(b"\n")


def partial_path(out_path):
    return out_path + ".partial.jsonl"


def labeled_steps(path):
    """Read committed (question, trajectory, 1-based depth) label keys."""
    repair_trailing_newline(path)
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as source:
            for row in map(json.loads, filter(str.strip, source)):
                key = (int(row["qid"]), int(row["traj_idx"]), int(row["depth"]))
                if key in done or key[2] < 1:
                    raise ValueError(f"Duplicate or invalid step label {key} in {path}")
                done.add(key)
    return done


def _question_blocks(path):
    seen = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    qid, records = int(row["qid"]), row["records"]
                    if qid in seen or not isinstance(records, list):
                        raise ValueError("duplicate question or invalid record list")
                    seen.add(qid)
                except (KeyError, TypeError, ValueError) as error:
                    raise ValueError(f"{path}, line {line_number}: invalid question block") from error
                yield qid, records


def load_done_qids(path):
    repair_trailing_newline(path)
    return {qid for qid, _ in _question_blocks(path)}


def append_question(pf, qid, q_records):
    pf.write(json.dumps({"qid": int(qid), "records": q_records}, ensure_ascii=False) + "\n")
    pf.flush()


def read_partial_records(path, expected_qids):
    blocks = dict(_question_blocks(path))
    if blocks.keys() != expected_qids:
        raise ValueError(f"Scoring pool differs from the requested split: "
                         f"{len(expected_qids - blocks.keys())} missing, "
                         f"{len(blocks.keys() - expected_qids)} unexpected questions")
    return [record for records in blocks.values() for record in records]
