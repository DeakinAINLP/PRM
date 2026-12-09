"""Question-level partial records for interrupted scoring runs."""

import json, os

def repair_trailing_newline(path):
    """If a prior crash left a torn final line (no trailing '\\n'), truncate it away so a
    resumed append starts on a clean line. Without this the torn fragment fuses with the first
    resumed record into ONE unparseable line -> that record is silently dropped on read-back.
    Scans backward in 64KB chunks (no full-file read; labels.jsonl can be millions of lines)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as fh:
        fh.seek(-1, os.SEEK_END)
        if fh.read(1) == b"\n":
            return
        pos = fh.seek(0, os.SEEK_END)
        while pos > 0:
            step = min(65536, pos); pos -= step
            fh.seek(pos); buf = fh.read(step)
            nl = buf.rfind(b"\n")
            if nl != -1:
                fh.seek(pos + nl + 1); fh.truncate(); return
        fh.seek(0); fh.truncate()

def partial_path(out_path):
    return out_path + ".partial.jsonl"

def load_done_qids(path):
    """set of qids with a complete record-block already on disk (skip these on resume)."""
    done = set()
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(int(json.loads(line)["qid"]))
                except Exception:
                    continue
    return done

def append_question(pf, qid, q_records):
    """commit one fully-scored question (call AFTER all its trajectories are scored), then flush."""
    pf.write(json.dumps({"qid": int(qid), "records": q_records}, ensure_ascii=False) + "\n")
    pf.flush()

def read_partial_records(path):
    """authoritative flat record list from the partial; last write per qid wins (dup-safe)."""
    by_qid = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    by_qid[int(r["qid"])] = r["records"]
                except Exception:
                    continue
    recs = []
    for v in by_qid.values():
        recs.extend(v)
    return recs
