"""Compare native trajectory rankings and pairwise errors on a common candidate pool."""

import argparse, os, sys
import numpy as np
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

def load_cache(path):
    c = torch.load(path, map_location="cpu", weights_only=True)
    return c["method"], c["records"], c.get("score_variant_default")

def key(r):
    return (int(r["qid"]), int(r["traj_idx"]))

def within_q_auc(qgroups, sc):
    """mean over questions (with >=1 correct and >=1 wrong) of P(score_correct > score_wrong)."""
    vals = []
    for g in qgroups.values():
        cs = [sc[k] for k, ic in g if ic]
        ws = [sc[k] for k, ic in g if not ic]
        if not cs or not ws:
            continue
        c = np.array(cs)[:, None]; w = np.array(ws)[None, :]
        vals.append(((c > w).mean() + 0.5 * (c == w).mean()))
    return float(np.mean(vals)) if vals else float("nan")

def bon_em(qgroups, sc):
    hit = []
    for g in qgroups.values():
        best = max(g, key=lambda ki: sc[ki[0]])
        hit.append(1.0 if best[1] else 0.0)
    return float(np.mean(hit)) if hit else float("nan")

def midranks(values):
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def spearman(a, b):
    """Spearman correlation within one question, using average ranks for ties."""
    ra, rb = midranks(a), midranks(b)
    ra = ra - ra.mean()
    rb = rb - rb.mean()
    denominator = np.sqrt(np.dot(ra, ra) * np.dot(rb, rb))
    return float(np.dot(ra, rb) / denominator) if denominator else float("nan")


def mean_question_spearman(groups, left, right):
    values = [spearman([left[key] for key, _ in candidates],
                       [right[key] for key, _ in candidates]) for candidates in groups.values()]
    defined = [value for value in values if np.isfinite(value)]
    return float(np.mean(defined)) if defined else float("nan")


def l2a(qgroups, scA, scB):
    hit = []
    for g in qgroups.values():
        tA = max(g, key=lambda ki: scA[ki[0]])
        tB = max(g, key=lambda ki: scB[ki[0]])
        hit.append(1.0 if (tA[1] or tB[1]) else 0.0)
    return float(np.mean(hit)) if hit else float("nan")

AGGS = ["min", "mean", "last", "skip_last_mean", "geomean", "product"]

def agg_traj(steps, how):
    s = np.asarray(steps, dtype=float)
    if s.size == 0:
        return float("nan")
    if how == "min":            return float(s.min())
    if how == "mean":           return float(s.mean())
    if how == "last":           return float(s[-1])
    if how == "skip_last_mean": return float(s[:-1].mean()) if s.size > 1 else float(s.mean())
    if how == "product":        return float(np.prod(np.clip(s, 1e-6, 1.0)))
    if how == "geomean":        return float(np.exp(np.log(np.clip(s, 1e-6, 1.0)).mean()))
    raise ValueError(f"unknown aggregation: {how}")

def coverage(qgroups):
    """fraction of questions where conditional ranking is DEFINED (>=1 correct AND >=1 wrong)."""
    if not qgroups:
        return float("nan")
    d = sum(1 for g in qgroups.values() if any(ic for _, ic in g) and any(not ic for _, ic in g))
    return float(d / len(qgroups))

def cand_pool_oracle(qgroups):
    """fraction of questions with >=1 correct candidate = upper bound for ANY selection method."""
    if not qgroups:
        return float("nan")
    return float(np.mean([1.0 if any(ic for _, ic in g) else 0.0 for g in qgroups.values()]))

def mcnemar(n_a_only, n_b_only):
    """continuity-corrected McNemar on discordant selection pairs (b=A-right/B-wrong, c=A-wrong/B-right).
    Returns (chi2 stat, approx p) for 'do A and B select differently'."""
    from math import erfc, sqrt
    b, c = int(n_a_only), int(n_b_only)
    if b + c == 0:
        return 0.0, 1.0
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return float(stat), float(erfc(sqrt(stat / 2.0)))

def pair_overlap(qgroups, scA, scB):
    """per-question 2×2 error overlap of two heads' argmax selections (complementarity is about
    decorrelated ERRORS, not decorrelated scores). Cells are fractions of questions:
      both_right / a_only(A right, B wrong) / b_only / neither.
    Derived: single_A=br+ao, single_B=br+bo, l2a(=≥1 right)=1−neither,
      routing_zone(=exactly-1 right)=ao+bo (where a perfect router beats either single),
      lift = l2a − max(single_A, single_B)."""
    cbb = cao = cbo = cne = 0
    for g in qgroups.values():
        a = max(g, key=lambda ki: scA[ki[0]])[1]
        b = max(g, key=lambda ki: scB[ki[0]])[1]
        if a and b:   cbb += 1
        elif a:       cao += 1
        elif b:       cbo += 1
        else:         cne += 1
    nq = cbb + cao + cbo + cne
    if nq == 0:
        return None
    br, ao, bo, ne = cbb / nq, cao / nq, cbo / nq, cne / nq
    sA, sB = br + ao, br + bo
    return {"both_right": br, "a_only": ao, "b_only": bo, "neither": ne, "df": ne,
            "single_A": sA, "single_B": sB, "l2a": br + ao + bo,
            "routing_zone": ao + bo, "lift": (br + ao + bo) - max(sA, sB),

            "rescue_b_from_a": (cbo / (cbo + cne)) if (cbo + cne) else 0.0,
            "rescue_a_from_b": (cao / (cao + cne)) if (cao + cne) else 0.0,
            "n_a_only": cao, "n_b_only": cbo, "nq": nq}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caches", nargs="+", required=True)
    ap.add_argument("--candidate-cap", type=int, default=32,
                    help="keep candidate slots 0 through cap-1; the MedQA experiment uses 32")
    ap.add_argument("--allow-partial", action="store_true",
                    help="analyze the intersection if some candidate records are missing")
    ap.add_argument("--variant", nargs="*", default=[], help="method:variant to force (e.g. confidence:lp_min)")
    ap.add_argument("--agg", nargs="*", default=[],
                    help="method:aggregation to force from per-step scores (e.g. correctness:mean); "
                         "aggregations: min|mean|last|skip_last_mean|product")
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="B question-resamples for Sel-Acc stability (0=off; e.g. 1000)")
    ap.add_argument("--out", default="complementarity.md")
    args = ap.parse_args()
    if args.candidate_cap < 2:
        ap.error("--candidate-cap must be at least two")
    if any(os.path.realpath(args.out) == os.path.realpath(p) for p in args.caches):
        ap.error("--out must differ from the input caches")

    forced = dict(x.split(":") for x in args.variant)

    forced_agg = dict(x.split(":") for x in args.agg)
    if forced.keys() & forced_agg.keys():
        ap.error("choose either an aggregation or a variant for each method")

    methods, scores, iscorr = [], {}, {}
    variant_tables = {}
    step_tables = {}
    for path in args.caches:
        m, recs, vdef = load_cache(path)
        recs = [r for r in recs if 0 <= int(r["traj_idx"]) < args.candidate_cap]
        if m in scores:
            base = m; i = 2
            while f"{base}#{i}" in scores:
                i += 1
            m = f"{base}#{i}"
            print(f"WARN duplicate method name '{base}' -> renamed '{m}' "
                  f"(from {os.path.basename(path)}); pass --method_name to give it a real name",
                  file=sys.stderr)
        methods.append(m)
        sc = {}
        for r in recs:
            k = key(r)
            outcome = r["is_correct"]
            if type(outcome) not in (bool, int) or outcome not in (0, 1):
                raise ValueError(f"{m}: candidate {k} has an invalid correctness label")
            if k in iscorr and iscorr[k] != bool(outcome):
                raise ValueError(f"scorers disagree on the correctness label for candidate {k}")
            if k in sc:
                raise ValueError(f"{m}: duplicate candidate {k}")
            iscorr[k] = bool(outcome)
            if m in forced_agg:
                if len(r.get("step_scores", [])) == 0:
                    raise ValueError(f"{m}: requested aggregation needs step scores for candidate {k}")
                sc[k] = agg_traj(r["step_scores"], forced_agg[m])
            elif m in forced:
                if forced[m] not in r.get("variants", {}):
                    raise ValueError(f"{m}: missing requested variant {forced[m]} for candidate {k}")
                sc[k] = float(r["variants"][forced[m]])
            else:
                sc[k] = float(r["score"])
        if not all(np.isfinite(value) for value in sc.values()):
            raise ValueError(f"{m}: trajectory scores must be finite")
        scores[m] = sc
        if any("variants" in r for r in recs):
            variant_tables[m] = recs
        if any("step_scores" in r for r in recs):
            step_tables[m] = recs

    unknown = (forced.keys() | forced_agg.keys()) - scores.keys()
    if unknown:
        ap.error(f"no input cache for {', '.join(sorted(unknown))}")
    common = set.intersection(*[set(sc) for sc in scores.values()])
    if not common:
        raise ValueError("scoring caches have no common candidate IDs")
    if not args.allow_partial:
        if any(keys.keys() != common for keys in scores.values()):
            raise ValueError("candidate IDs differ across caches; see --allow-partial")
        by_question = {}
        for q, t in common:
            by_question.setdefault(q, set()).add(t)
        expected = set(range(args.candidate_cap))
        if any(ids != expected for ids in by_question.values()):
            raise ValueError("incomplete question pool; specify --candidate-cap or --allow-partial")
    qgroups = {}
    for k in sorted(common):
        qgroups.setdefault(k[0], []).append((k, iscorr[k]))
    n_q = len(qgroups)

    L = [f"# PRM complementarity (methods: {', '.join(methods)})\n",
         f"joined trajectories = {len(common)} over {n_q} questions\n",
         f"question set: cond-rank coverage (both classes present) = {coverage(qgroups):.3f}; "
         f"**candidate-pool oracle (any-correct) = {cand_pool_oracle(qgroups):.3f}** (upper bound for any selector)\n"]

    for m, recs in variant_tables.items():
        vnames = sorted(next(r["variants"] for r in recs if "variants" in r).keys())
        L.append(f"\n## Variant results — {m}\n")
        L.append("| variant | within-Q AUC | BoN-EM |\n|---|---|---|")
        for v in vnames:
            scv = {key(r): float(r["variants"][v]) for r in recs if "variants" in r}
            scv = {k: scv[k] for k in common if k in scv}
            if scv.keys() != common:
                continue
            L.append(f"| {v} | {within_q_auc(qgroups, scv):.3f} | {bon_em(qgroups, scv):.3f} |")

    for m, recs in step_tables.items():
        step_map = {key(r): r["step_scores"] for r in recs if "step_scores" in r}
        step_map = {k: step_map[k] for k in common if k in step_map}
        if step_map.keys() != common:
            continue
        allv = np.concatenate([np.asarray(v, float) for v in step_map.values()]) if step_map else np.array([])
        in01 = allv.size > 0 and float(np.nanmin(allv)) >= 0.0 and float(np.nanmax(allv)) <= 1.0

        aggs = [a for a in AGGS if a not in ("product", "geomean") or in01]
        L.append(f"\n## aggregation sweep — {m} (per-step→trajectory; no agg assumed optimal)\n")
        if not in01:
            L.append("_(product/geomean skipped: step scores not in [0,1] → not a probability)_\n")
        L.append("| aggregation | Sel-Acc | cond-rank AUC |\n|---|---|---|")
        for a in aggs:
            scv = {k: agg_traj(step_map[k], a) for k in step_map}
            au, em = within_q_auc(qgroups, scv), bon_em(qgroups, scv)
            L.append(f"| {a} | {em:.3f} | {au:.3f} |")

    L.append("\n## per-method (primary = Selection Accuracy; cond-rank AUC = within-Q diagnostic)\n"
             "| method | **Sel-Acc** | cond-rank AUC |\n|---|---|---|")
    for m in methods:
        L.append(f"| {m} | **{bon_em(qgroups, scores[m]):.3f}** | {within_q_auc(qgroups, scores[m]):.3f} |")

    if len(methods) >= 2:
        corrM = np.array([[mean_question_spearman(qgroups, scores[a], scores[b])
                           for b in methods] for a in methods])
        ci = {m: i for i, m in enumerate(methods)}
        L.append("\n## Mean within-question Spearman correlation\n| | " + " | ".join(methods) + " |\n|" + "---|" * (len(methods) + 1))
        for i, a in enumerate(methods):
            row = [f"{corrM[i, j]:.2f}" if np.isfinite(corrM[i, j]) else "—" for j in range(len(methods))]
            L.append(f"| **{a}** | " + " | ".join(row) + " |")
        L.append("\n## Pair selection oracle (at least one PRM selected correctly)\n| | " + " | ".join(methods) + " |\n|" + "---|" * (len(methods) + 1))
        singles = {m: bon_em(qgroups, scores[m]) for m in methods}
        for a in methods:
            row = []
            for b in methods:
                row.append("—" if a == b else f"{l2a(qgroups, scores[a], scores[b]):.3f}")
            L.append(f"| **{a}** | " + " | ".join(row) + " |")

        L.append("\n## Partner with greatest headroom for each PRM\n| method | within-Q AUC | best pair | L2a | lift |\n|---|---|---|---|---|")
        for a in methods:
            best = None
            for b in methods:
                if a == b:
                    continue
                v = l2a(qgroups, scores[a], scores[b]); lift = v - max(singles[a], singles[b])
                if best is None or lift > best[2]:
                    best = (b, v, lift)
            if best:
                L.append(f"| {a} | {within_q_auc(qgroups, scores[a]):.3f} | {best[0]} | {best[1]:.3f} | {best[2]:+.3f} |")

        upairs = [(methods[i], methods[j]) for i in range(len(methods)) for j in range(i + 1, len(methods))]
        overlap = {ab: pair_overlap(qgroups, scores[ab[0]], scores[ab[1]]) for ab in upairs}
        L.append("\n## error-overlap 2×2 + double-fault + asymmetric rescue per pair (A=left, B=right)\n"
                 "| pair (A+B) | both | A-only | B-only | DF | routing | L2a | lift | rescue B←A | rescue A←B | McNemar p |\n"
                 "|---|---|---|---|---|---|---|---|---|---|---|")
        for a, b in upairs:
            o = overlap[(a, b)]
            _, p = mcnemar(o["n_a_only"], o["n_b_only"])
            L.append(f"| {a}+{b} | {o['both_right']:.3f} | {o['a_only']:.3f} | {o['b_only']:.3f} | "
                     f"{o['df']:.3f} | {o['routing_zone']:.3f} | {o['l2a']:.3f} | {o['lift']:+.3f} | "
                     f"{o['rescue_b_from_a']:.2f} | {o['rescue_a_from_b']:.2f} | {p:.3f} |")

        L.append("\n## Pair headroom and rank correlation, ordered by headroom\n"
                 "| pair | corr | routing-zone | L2a-lift |\n|---|---|---|---|")
        for a, b in sorted(upairs, key=lambda ab: overlap[ab]["lift"], reverse=True):
            L.append(f"| {a}+{b} | {corrM[ci[a], ci[b]]:.2f} | {overlap[(a, b)]['routing_zone']:.3f} | "
                     f"{overlap[(a, b)]['lift']:+.3f} |")

    if args.bootstrap > 0 and n_q > 0:
        groups_list = list(qgroups.values())
        rng = np.random.default_rng(0)
        def acc_on(sc, gl):
            return float(np.mean([1.0 if max(g, key=lambda ki: sc[ki[0]])[1] else 0.0 for g in gl]))
        accs = {m: [] for m in methods}
        for _ in range(args.bootstrap):
            idx = rng.integers(0, len(groups_list), size=len(groups_list))
            gl = [groups_list[i] for i in idx]
            for m in methods:
                accs[m].append(acc_on(scores[m], gl))
        L.append(f"\n## bootstrap stability — Sel-Acc over {args.bootstrap} question resamples\n"
                 "| method | Sel-Acc mean | ±std |\n|---|---|---|")
        for m in methods:
            a = np.asarray(accs[m]); L.append(f"| {m} | {a.mean():.3f} | {a.std():.3f} |")

    L.append("\nSelection accuracy is the fraction of questions on which the chosen trajectory is correct. "
             "Conditional AUC is averaged over questions containing both outcomes. Pair headroom is "
             "the percentage-point gain available by choosing between the two individual selections. "
             "Rank correlations are computed within each question and averaged over the questions "
             "where both PRM rankings have nonzero variance.")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    print("\n".join(L))
    print(f"\nwrote -> {args.out}")

if __name__ == "__main__":
    main()
