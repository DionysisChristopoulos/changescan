"""ChangeScan (main paper, Sec. 5): training-free change localization with any frozen VLM.

For a query q = (s_b, s_a) and every view of every image (the full image and the cells of a 3x3 grid):

  curve     rho_s(t) = <x_t, w_s>, the cosine of image t with the centered embedding w_s of state s       (Eq. 2)
  change    c: the rise of s_a and / or the fall of s_b between two images                                 (Eq. 3)
  presence  p: s_b before and / or s_a after                                                                (Eq. 4)
  score     S = sqrt(c p), on ReLU-clipped terms                                                            (Eq. 5)

Where: every *span* (t_b < t_a) is scored and a location by its best span. When and where-and-when: every *step*
(t-1, t) is scored with weighted means of the curve in a window before and after it (Eq. 6); a transition pairs a step
where s_b falls with a later (or the same) step where s_a rises. The grid (Eq. 7): every candidate is scored on the
full image and on each cell, and its final score is (z(S_full) + z(max over cells S_cell)) / 2, where z standardizes
over all candidates of the query.

Everything is vectorized: one query is a few matrix products over the Index.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from .index import Index, embed_terms
from .queries import Query

EPS = 1e-6


@dataclass(frozen=True)
class Settings:
    """The paper's setting; every field below is one row of the ablation (main paper, Table 3)."""
    lam: float = 0.5                  # Eq. 5: weight of presence; S = (c + eps)^(1 - lam) (p + eps)^lam
    lam_c: float = 0.5                # Eq. 3: weight of the fall of s_b in a transition (spans)
    centering: bool = True            # Eq. 2: center the state embeddings with the corpus mean
    presence: bool = True             # Eq. 4: False -> S = c (lam = 0)
    change: str = "mean"              # Eq. 3, transitions (spans): mean | product | gmean
    presence_mode: str = "product"    # Eq. 4, transitions (spans): product | sum | gmean
    combine: str = "gmean"            # Eq. 5: gmean | sum | product
    window: tuple = (3, 3, 2, True, "exp", 0.7)   # Eq. 6: (l_p, l_b, l_a, state-aware anchor, weights, gamma)
    grid: bool = True                 # Eq. 7: vote of the full image and the best grid cell
    where_from: str = "spans"         # spans | steps
    when_from: str = "steps"          # steps | spans
    spans: str = "all"                # all | endpoint (first and last image only)

    NO_WINDOW = (1, 1, 1, False, "exp", 0.7)


# The rows of Table 3 (main paper), as changes to the default.
ABLATIONS = {
    "default": {},
    "no_centering": {"centering": False},
    "change_product": {"change": "product"},
    "change_gmean": {"change": "gmean"},
    "no_presence": {"presence": False},
    "presence_sum": {"presence_mode": "sum"},
    "presence_gmean": {"presence_mode": "gmean"},
    "score_sum": {"combine": "sum"},
    "score_product": {"combine": "product"},
    "no_window": {"window": Settings.NO_WINDOW},
    "no_grid": {"grid": False},
    "steps_for_where": {"where_from": "steps"},
    "spans_for_when": {"when_from": "spans"},
    "first_last": {"spans": "endpoint", "when_from": "spans"},
}


@dataclass
class Candidates:
    """Scored candidate intervals of one query: location index, t_b, t_a, score (numpy arrays)."""
    loc: np.ndarray
    tb: np.ndarray
    ta: np.ndarray
    score: np.ndarray


def _weights(d, L, fn, gamma):
    d = d.astype(np.float64)
    if fn == "uniform":
        return np.ones_like(d)
    if fn == "linear":
        return np.clip(1.0 - d / float(max(1, L)), 1e-6, None)
    return np.exp(-gamma * d)


def step_matrices(T: int, kind: str, window: tuple):
    """(T-1, T) matrices P, C: presence and change of every step t = 1..T-1 as linear maps of a curve (Eq. 6).
    A reduction looks at s_b before the step (presence) and at its fall across it; an addition at s_a after the step.
    With the state-aware anchor, the side of the change window opposite to the state is a single image."""
    lp, lb, la, anchor, fn, g = window
    cb, ca = (lb, 1 if anchor else la) if kind == "reduction" else (1 if anchor else lb, la)
    P, C = np.zeros((T - 1, T)), np.zeros((T - 1, T))
    for i in range(1, T):
        if kind == "reduction":
            pidx = np.arange(max(0, i - max(1, lp)), i); pd = i - pidx
        else:
            pidx = np.arange(i, min(T - 1, i + max(1, lp) - 1) + 1); pd = pidx - i
        pw = _weights(pd, len(pidx), fn, g)
        P[i - 1, pidx] = pw / (pw.sum() + 1e-12)
        B = np.arange(max(0, i - max(1, cb)), i)
        A = np.arange(i, min(T - 1, i + max(1, ca) - 1) + 1)
        wB, wA = _weights(i - B, max(1, cb), fn, g), _weights(A - i, max(1, ca), fn, g)
        den = wB.sum() * wA.sum() + 1e-12
        sgn = 1.0 if kind == "reduction" else -1.0
        C[i - 1, B] += sgn * wA.sum() * wB / den
        C[i - 1, A] -= sgn * wB.sum() * wA / den
    return P, C


class ChangeScan:
    def __init__(self, index: Index, settings: Settings = Settings(), device: Optional[str] = None,
                 dtype: torch.dtype = torch.float32, encoder=None):
        self.index, self.s, self.encoder = index, settings, encoder
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.dtype = dtype
        img = index.image if settings.grid else index.image[:1]
        X = img.to(self.dev, dtype)
        self.X = X / X.norm(dim=-1, keepdim=True)                                     # (V, N, D)
        self.unit = index.unit.to(self.dev, dtype)
        self.text = (index.centered if settings.centering else index.unit).to(self.dev, dtype)
        off = np.concatenate([[0], np.cumsum(index.T)])
        by_T = {}
        for l, T in enumerate(index.T):
            if T >= 2:
                by_T.setdefault(T, []).append(l)
        self.groups = {T: (np.array(ls), torch.as_tensor(np.stack([np.arange(off[l], off[l] + T) for l in ls]),
                                                        device=self.dev)) for T, ls in sorted(by_T.items())}
        self._mats, self._pairs = {}, {}

    # ------------------------------------------------------------------ helpers
    def with_settings(self, **changes) -> "ChangeScan":
        return ChangeScan(self.index, replace(self.s, **changes), self.dev, self.dtype, self.encoder)

    def nearest_term(self, state: str) -> int:
        """The corpus term nearest to a state (cosine of the template means, uncentered); ChangeScan uses its centered
        embedding. A state outside the Index needs the encoder."""
        v = self.index.states.get(state)
        if v is None:
            if self.encoder is None:
                raise KeyError(f"state {state!r} is not in the Index; pass encoder= to embed new states")
            v = embed_terms(self.encoder, [state])[1][0]
            self.index.states[state] = v
        return int(torch.topk(self.unit @ v.to(self.dev, self.dtype), k=1).indices[0])

    def curve(self, state: str) -> torch.Tensor:
        """rho_s over all views and images: (V, N)."""
        return (self.X @ self.text[[self.nearest_term(state)]].T).mean(-1)

    def _m(self, T, kind):
        if (T, kind) not in self._mats:
            P, C = step_matrices(T, kind, self.s.window)
            self._mats[(T, kind)] = (torch.as_tensor(P, device=self.dev, dtype=self.dtype),
                                     torch.as_tensor(C, device=self.dev, dtype=self.dtype))
        return self._mats[(T, kind)]

    def _p(self, T):
        if T not in self._pairs:
            I, J = np.triu_indices(T, 1)
            if self.s.spans == "endpoint":
                keep = (I == 0) & (J == T - 1)
                I, J = I[keep], J[keep]
            a, b = np.triu_indices(T - 1)                    # transition steps: fall at a+1 <= rise at b+1
            self._pairs[T] = tuple(torch.as_tensor(x, device=self.dev) for x in (I, J, a, b))
        return self._pairs[T]

    def _combine(self, c, p):
        s = self.s
        if not s.presence:
            return c + EPS
        if s.combine == "sum":
            return (1 - s.lam) * c + s.lam * p
        if s.combine == "product":
            return (c + EPS) * (p + EPS)
        if s.lam == 0.5:
            return (c + EPS).sqrt() * (p + EPS).sqrt()
        return (c + EPS) ** (1 - s.lam) * (p + EPS) ** s.lam

    # ------------------------------------------------------------------ scoring
    @torch.no_grad()
    def scan(self, q: Query):
        """Per-view scores of the spans and of the steps: lists over sequence lengths of (scores (V, L, P), t_b, t_a)."""
        s, lam_c = self.s, self.s.lam_c
        if q.kind == "transition":
            CX, CY = self.curve(q.before), self.curve(q.after)
        else:
            CM = self.curve(q.after if q.kind == "addition" else q.before)
        spans, steps = [], []
        for T, (_, idx) in self.groups.items():
            I, J, a, b = self._p(T)
            if q.kind == "transition":
                X, Y = CX[:, idx], CY[:, idx]                                            # (V, L, T)
                rise, fall = (Y[..., J] - Y[..., I]).clamp(min=0), (X[..., I] - X[..., J]).clamp(min=0)
                if s.change == "product":
                    c = rise * fall
                elif s.change == "gmean":
                    c = (rise * fall).sqrt()
                else:
                    c = (1 - lam_c) * (Y[..., J] - Y[..., I]).clamp(min=0) + lam_c * (X[..., I] - X[..., J]).clamp(min=0)
                pb, pa = X[..., I].clamp(min=0), Y[..., J].clamp(min=0)
                p = 0.5 * (pb + pa) if s.presence_mode == "sum" else (pb * pa).sqrt() if s.presence_mode == "gmean" else pb * pa
                spans.append((self._combine(c, p), I, J))
                Pr, Cr = self._m(T, "reduction")
                Pa, Ca = self._m(T, "addition")
                sx = self._combine((X @ Cr.T).clamp(min=0), (X @ Pr.T).clamp(min=0))   # fall of s_b at each step
                sy = self._combine((Y @ Ca.T).clamp(min=0), (Y @ Pa.T).clamp(min=0))   # rise of s_a at each step
                steps.append((0.5 * (sx[..., a] + sy[..., b]), a, b + 1))
            else:
                Z = CM[:, idx]
                d = (Z[..., J] - Z[..., I]) if q.kind == "addition" else (Z[..., I] - Z[..., J])
                pres = Z[..., J] if q.kind == "addition" else Z[..., I]
                spans.append((self._combine(d.clamp(min=0), pres.clamp(min=0)), I, J))
                Pm, Cm = self._m(T, q.kind)
                sc = self._combine((Z @ Cm.T).clamp(min=0), (Z @ Pm.T).clamp(min=0))
                ar = torch.arange(1, T, device=self.dev)
                steps.append((sc, ar - 1, ar))
        return spans, steps

    def _vote(self, parts) -> torch.Tensor:
        full = torch.cat([sc[0].reshape(-1) for sc, _, _ in parts])
        if parts[0][0].shape[0] == 1:
            return full
        best = torch.cat([sc[1:].amax(0).reshape(-1) for sc, _, _ in parts])
        z = lambda x: (x - x.mean()) / x.std(unbiased=False).clamp(min=1e-12)
        return 0.5 * (z(full) + z(best))

    def _collect(self, parts, vals) -> Candidates:
        vals = vals.cpu().numpy()
        loc, tb, ta, sc, o = [], [], [], [], 0
        for (s_, I, J), (T, (ls, _)) in zip(parts, self.groups.items()):
            P = len(I)
            loc.append(np.repeat(ls, P)); tb.append(np.tile(I.cpu().numpy(), len(ls))); ta.append(np.tile(J.cpu().numpy(), len(ls)))
            sc.append(vals[o:o + len(ls) * P]); o += len(ls) * P
        return Candidates(*(np.concatenate(x) for x in (loc, tb, ta, sc)))

    def candidates(self, q: Query) -> tuple[Candidates, Candidates]:
        """(where, when): the voted candidates that rank locations (where) and intervals (when, where and when)."""
        spans, steps = self.scan(q)
        out = {"spans": self._collect(spans, self._vote(spans)), "steps": self._collect(steps, self._vote(steps))}
        return out[self.s.where_from], out[self.s.when_from]

    # ------------------------------------------------------------------ the three tasks
    def search(self, q: Query, top: int = 100) -> dict:
        """Where: locations ranked by their best candidate. When: the best interval of every location.
        Where and when: all intervals of all locations, ranked."""
        where, when = self.candidates(q)
        nloc = len(self.index.keys)
        loc_score = np.full(nloc, -np.inf)
        np.maximum.at(loc_score, where.loc, where.score)
        order = np.argsort(-loc_score, kind="stable")[:top]
        best = {}
        for i in np.argsort(-when.score, kind="stable"):
            best.setdefault(int(when.loc[i]), (int(when.tb[i]), int(when.ta[i]), float(when.score[i])))
        both = np.argsort(-when.score, kind="stable")[:top]
        keys = self.index.keys
        return {"where": [(keys[l], float(loc_score[l])) for l in order],
                "when": {keys[l]: v for l, v in best.items()},
                "where_and_when": [(keys[when.loc[i]], int(when.tb[i]), int(when.ta[i]), float(when.score[i])) for i in both]}


def write_candidates(path, results: dict, keys: list) -> None:
    """results: {query key: Candidates} -> CSV (gzip if path ends in .gz): query,source,location,t_b,t_a,score."""
    import gzip
    op = gzip.open if str(path).endswith(".gz") else open
    with op(path, "wt") as f:
        f.write("query,source,location,t_b,t_a,score\n")
        for qk, c in results.items():
            for l, a, b, s in zip(c.loc, c.tb, c.ta, c.score):
                src, loc = keys[l]
                f.write(f"{qk},{src},{loc},{int(a)},{int(b)},{float(s):.9g}\n")
