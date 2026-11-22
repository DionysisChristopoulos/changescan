"""Metrics (main paper, Sec. 3; supplementary, "Evaluation Details").

Input: {query key: {location key: [(t_b, t_a, score), ...]}}, every candidate a method scored.

* Where (AP_S): locations ranked by their best candidate; a location is a hit if it is positive.
* When (AP_T): at each positive location, its candidates ranked; a candidate is a hit if its interval error
  ATE = max(|t_b - t_b*|, |t_a - t_a*|) to an unmatched target is <= delta (one-to-one, greedy in rank order); AP over
  the location's targets, averaged over the positive locations.
* Where and when (AP_ST): all candidates of all locations in one ranking, every interval of every location a target.
* delta in {0, 1}, averaged; mAP = mean over queries with >= 1 positive location.
* Ties are broken by a fixed pseudo-random key (blake2b of the item), and candidates a method did not score are
  ranked after all scored ones, in the same pseudo-random order, so every method ranks every interval.

Also reported: AP_ST_loc (each location ranked once, a hit if its best candidate is within delta), the mean ATE of
the best candidate, mean-ATE variants (mode "mean"), and micro-averaged APs over queries (muAP_*).
"""
from __future__ import annotations

import hashlib
import math
from collections import defaultdict

import numpy as np

MAIN_DELTAS = (0, 1)


def tiebreak(*parts) -> float:
    h = hashlib.blake2b("|".join(str(p) for p in parts).encode(), digest_size=8).digest()
    return int.from_bytes(h, "little") / 2.0 ** 64


def ate(pred, tgt, mode="max") -> float:
    db, da = abs(pred[0] - tgt[0]), abs(pred[1] - tgt[1])
    return max(db, da) if mode == "max" else 0.5 * (db + da)


def ap_from_hits(hits, n_targets) -> float:
    if n_targets <= 0:
        return float("nan")
    h = np.asarray(hits, dtype=np.float64)
    if h.size == 0:
        return 0.0
    return float(np.sum(h * np.cumsum(h) / np.arange(1, h.size + 1)) / n_targets)


def _match(ranked, targets, delta, mode) -> list:
    """Greedy one-to-one matching of ranked intervals to targets -> 0/1 hits in rank order."""
    unmatched, hits = list(targets), []
    for c in ranked:
        best, best_e = None, None
        for k, t in enumerate(unmatched):
            e = ate(c, t, mode)
            if e <= delta and (best_e is None or e < best_e):
                best, best_e = k, e
        hits.append(0 if best is None else 1)
        if best is not None:
            unmatched.pop(best)
    return hits


def _prepare(q, cand_q, all_locs, unscored, loc_scores_q=None):
    """Per location: intervals by (score desc, tie-break), location score, predicted interval; duplicates keep their
    max score; with unscored='last', every unscored interval follows, at score -inf. The location score is the best
    candidate's score, or `loc_scores_q[loc]` when a method scores locations separately."""
    out = {}
    for loc, lst in cand_q.items():
        best = {}
        for tb, ta, s in lst:
            tb, ta, s = int(tb), int(ta), float(s)
            if tb < ta and math.isfinite(s) and ((tb, ta) not in best or s > best[(tb, ta)]):
                best[(tb, ta)] = s
        if not best:
            continue
        order = sorted(best.items(), key=lambda kv: (-kv[1], tiebreak(q, loc[0], loc[1], kv[0][0], kv[0][1])))
        cs = [p for p, _ in order]
        ls = order[0][1] if loc_scores_q is None else float(loc_scores_q.get(loc, float("nan")))
        out[loc] = {"cands": cs, "scores": [s for _, s in order], "pred": cs[0], "loc_score": ls}
    if unscored == "last":
        for key, T in all_locs:
            d = out.get(key)
            have = set(d["cands"]) if d else set()
            miss = [(i, j) for i in range(T) for j in range(i + 1, T) if (i, j) not in have]
            miss.sort(key=lambda p: tiebreak(q, "unscored", key[0], key[1], p[0], p[1]))
            if d is None:
                if not miss:
                    continue
                ls = float("-inf") if loc_scores_q is None else float(loc_scores_q.get(key, float("-inf")))
                out[key] = d = {"cands": [], "scores": [], "pred": miss[0], "loc_score": ls}
            d["cands"] = d["cands"] + miss
            d["scores"] = d["scores"] + [float("-inf")] * len(miss)
    if loc_scores_q is not None:                      # locations scored without candidates
        for loc, s in loc_scores_q.items():
            if loc not in out and math.isfinite(float(s)):
                out[loc] = {"cands": [], "scores": [], "pred": None, "loc_score": float(s)}
    return out


def _rank_locations(q, prep, unscored):
    keep = (lambda s: not math.isnan(s)) if unscored == "last" else math.isfinite
    items = [(loc, d["loc_score"]) for loc, d in prep.items() if keep(d["loc_score"])]
    items.sort(key=lambda x: (-x[1], tiebreak(q, x[0][0], x[0][1])))
    return [loc for loc, _ in items]


def evaluate_query(q, gt, prep, deltas, modes, unscored):
    iv, n_pos = gt.intervals[q], len(gt.intervals[q])
    res = {"query": q, "positive_locations": n_pos, "intervals": sum(len(v) for v in iv.values())}
    if n_pos == 0:
        return res, None
    ranked = _rank_locations(q, prep, unscored)
    pos = [1 if loc in iv else 0 for loc in ranked]
    res["AP_S"] = ap_from_hits(pos, n_pos)
    micro = {"S": (pos, n_pos), "ST_loc": {}, "T": {}}
    allc = sorted(((s, tiebreak(q, "ev", loc[0], loc[1], c[0], c[1]), loc, c)
                   for loc, d in prep.items() for c, s in zip(d["cands"], d["scores"])), key=lambda x: (-x[0], x[1]))
    for mode in modes:
        errs = {loc: min(ate(prep[loc]["pred"], t, mode) for t in tg)
                for loc, tg in iv.items() if loc in prep and prep[loc]["pred"] is not None}
        if mode == "max":
            res["mean_ATE"] = float(np.mean(list(errs.values()))) if errs else float("nan")
        for d in deltas:
            tag = f"{mode}@{d}"
            ap_locs = [ap_from_hits(_match(prep[loc]["cands"] if loc in prep else [], tg, d, mode), len(tg))
                       for loc, tg in iv.items()]
            res[f"AP_T_{tag}"] = float(np.mean(ap_locs))
            micro["T"][tag] = ap_locs
            st = [1 if (loc in errs and errs[loc] <= d) else 0 for loc in ranked]
            res[f"AP_ST_loc_{tag}"] = ap_from_hits(st, n_pos)
            micro["ST_loc"][tag] = (st, n_pos)
            unmatched, hits = {loc: list(tg) for loc, tg in iv.items()}, []
            for _, _, loc, c in allc:
                um = unmatched.get(loc)
                best, best_e = None, None
                for k, t in enumerate(um or []):
                    e = ate(c, t, mode)
                    if e <= d and (best_e is None or e < best_e):
                        best, best_e = k, e
                hits.append(0 if best is None else 1)
                if best is not None:
                    um.pop(best)
            res[f"AP_ST_{tag}"] = ap_from_hits(hits, res["intervals"])
    for mode in modes:
        for name in ("AP_T", "AP_ST", "AP_ST_loc"):
            vals = [res[f"{name}_{mode}@{d}"] for d in MAIN_DELTAS if f"{name}_{mode}@{d}" in res]
            if vals:
                res[f"{name}_{mode}"] = float(np.mean(vals))
    return res, micro


def evaluate(gt, cands, loc_scores=None, deltas=(0, 1), modes=("max",), unscored="last") -> dict:
    """-> {"mAP": {"S", "T", "ST"} in %, "macro": all macro metrics, "micro": ..., "per_query": ...}
    loc_scores: optional {query: {location key: score}} for methods that rank locations by their own score."""
    assert unscored in ("drop", "last")
    all_locs = [(l.key, l.T) for l in gt.locations]
    per_query, pooled, pooled_n, tloc = {}, defaultdict(list), defaultdict(int), defaultdict(list)
    for q in [x.key for x in gt.queries]:
        prep = _prepare(q, cands.get(q, {}), all_locs, unscored, None if loc_scores is None else loc_scores.get(q, {}))
        res, micro = evaluate_query(q, gt, prep, deltas, modes, unscored)
        per_query[q] = res
        if micro is None:
            continue
        ranked = _rank_locations(q, prep, unscored)
        sc = [(prep[l]["loc_score"], tiebreak(q, l[0], l[1])) for l in ranked]
        flags, n = micro["S"]
        pooled["S"] += [(s, t, f) for (s, t), f in zip(sc, flags)]; pooled_n["S"] += n
        for tag, (flags, n) in micro["ST_loc"].items():
            pooled[f"ST_loc_{tag}"] += [(s, t, f) for (s, t), f in zip(sc, flags)]; pooled_n[f"ST_loc_{tag}"] += n
        for tag, vals in micro["T"].items():
            tloc[tag] += vals
    qs = [q for q, r in per_query.items() if r.get("positive_locations", 0) > 0]
    keys = sorted({k for q in qs for k, v in per_query[q].items() if isinstance(v, float)})
    macro = {k: float(np.nanmean([per_query[q][k] for q in qs if k in per_query[q]])) for k in keys}
    micro_out = {}
    for name, items in pooled.items():
        items.sort(key=lambda x: (-x[0], x[1]))
        micro_out[f"muAP_{name}"] = ap_from_hits([f for _, _, f in items], pooled_n[name])
    for tag, vals in tloc.items():
        micro_out[f"muAP_T_{tag}"] = float(np.mean(vals)) if vals else float("nan")
    m = lambda k: 100 * macro[k] if k in macro else float("nan")
    return {"mAP": {"S": m("AP_S"), "T": m("AP_T_max"), "ST": m("AP_ST_max")}, "macro": macro, "micro": micro_out,
            "per_query": per_query, "num_queries": len(qs)}
