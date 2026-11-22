"""Classify, compare (Table 2): zero-shot post-classification comparison (Singh, 1989).

Every image (full image) is classified over a label set by a softmax of 100 x cosine with the corpus terms (uncentered
embeddings). Label sets: the states of the dataset's queries (each state = its nearest corpus term), or all 1,000
corpus terms. A candidate (t_b, t_a), over all pairs of images, scores how the queried labels change:
addition P_a(s) (1 - P_b(s)), reduction P_b(s) (1 - P_a(s)), transition P_b(s_b) P_a(s_a), with P_t the label
probabilities of image t. "top-1" keeps only the candidates whose top-1 labels change as the query says (the others
score 0).
"""
from __future__ import annotations

import numpy as np
import torch

from ..scan import Candidates, ChangeScan

CLASSIFY_COMPARE = {"top1_states": ("states", True), "probabilities_states": ("states", False),
                    "probabilities_corpus": ("corpus", False)}
TEMPERATURE = 100.0


def label_columns(cs: ChangeScan, queries, vocab: str) -> list:
    if vocab == "corpus":
        return list(range(cs.unit.shape[0]))
    return sorted({cs.nearest_term(s) for q in queries for s in q.states})


def probabilities(cs: ChangeScan, columns) -> np.ndarray:
    """(N, |columns|) label probabilities of every full image."""
    X = cs.X[0]                                                         # (N, D), normalized
    sims = (X @ cs.unit.T).double().cpu().numpy()[:, columns]
    logits = TEMPERATURE * sims
    logits -= logits.max(axis=1, keepdims=True)
    p = np.exp(logits)
    return p / p.sum(axis=1, keepdims=True)


def classify_compare_candidates(cs: ChangeScan, q, queries, variant: str, _cache: dict | None = None) -> Candidates:
    vocab, hard = CLASSIFY_COMPARE[variant]
    key = (id(cs), vocab)
    if _cache is not None and key in _cache:
        cols, P = _cache[key]
    else:
        cols = label_columns(cs, queries, vocab)
        P = probabilities(cs, cols)
        if _cache is not None:
            _cache[key] = (cols, P)
    col = {c: k for k, c in enumerate(cols)}
    top = P.argmax(axis=1)
    off = np.concatenate([[0], np.cumsum(cs.index.T)])
    if q.kind == "transition":
        x, y = col[cs.nearest_term(q.before)], col[cs.nearest_term(q.after)]
    else:
        s = col[cs.nearest_term(q.after if q.kind == "addition" else q.before)]
    loc, tb, ta, sc = [], [], [], []
    for l, T in enumerate(cs.index.T):
        if T < 2:
            continue
        I, J = np.triu_indices(T, 1)
        b, a = off[l] + I, off[l] + J
        if q.kind == "addition":
            score, ok = P[a, s] * (1 - P[b, s]), (top[a] == s) & (top[b] != s)
        elif q.kind == "reduction":
            score, ok = P[b, s] * (1 - P[a, s]), (top[b] == s) & (top[a] != s)
        else:
            score, ok = P[b, x] * P[a, y], (top[b] == x) & (top[a] == y)
        if hard:
            score = np.where(ok, score, 0.0)
        loc.append(np.full(len(I), l)); tb.append(I); ta.append(J); sc.append(score)
    return Candidates(*(np.concatenate(v) for v in (loc, tb, ta, sc)))
