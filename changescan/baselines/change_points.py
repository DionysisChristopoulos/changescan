"""Change points (Table 2): classical detectors run on the state curve of the full image.

The curve of a state is the one ChangeScan uses (cosine of the image with the centered embedding of the state's nearest
corpus term, main paper Eq. 2), on the full image only. Each detector turns a curve into a score for every boundary i
between images i-1 and i:

* CUSUM (Page, 1954): one-sided cumulative sum S_t = max(0, S_{t-1} + y_t - mu - k) (rising; falling mirrored), mu the
  mean of the curve, k = 0.1 std; boundary i scores S_{i-1}, times the mean shift across i in the queried direction.
* BOCPD (Adams and MacKay, 2007): posterior probability of a change point at i, Student-t observations with a
  Normal-Gamma prior (alpha 0.5, kappa 0.05, mu the curve mean, beta = var / 2), constant hazard 1 / max(3, T // 2).
* Linear segmentation (Truong et al., 2020): share of the error of a one-segment constant fit removed by splitting at
  i, 1 - SSE_2(i) / SSE_1.

Candidates follow the search space of the paper: an addition or a reduction scores the steps (i-1, i) with the curve of
its state (rising for an addition, falling for a reduction); a transition scores every pair (i_X - 1, i_Y), i_X <= i_Y,
by the mean of the fall of s_b at i_X and the rise of s_a at i_Y. These candidates rank locations (best candidate) and
intervals.
"""
from __future__ import annotations

import numpy as np
import torch

from ..scan import Candidates, ChangeScan, Settings

CHANGE_POINTS = ("cusum", "bocpd", "linear_segmentation")
CUSUM_K, BOCPD_ALPHA, BOCPD_KAPPA, BOCPD_LAM_MIN = 0.1, 0.5, 0.05, 3.0


# ---------------------------------------------------------------------------- boundary curves (index i = 1..T-1)
def cusum_curve(y: np.ndarray, rising: bool, gate: bool = True) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    T = len(y)
    out = np.full(T, -np.inf)
    if T < 2:
        return out
    mu, k = float(np.mean(y)), y.std() * CUSUM_K
    S, s = np.zeros(T), 0.0
    for t in range(T):
        s = max(0.0, s + (y[t] - mu - k)) if rising else max(0.0, s + (mu - y[t] - k))
        S[t] = s
    out[1:] = S[:-1]
    if gate:   # direction gate: mean after minus mean before, sign by direction
        for i in range(1, T):
            d = float(np.mean(y[i:])) - float(np.mean(y[:i]))
            out[i] = out[i] * (d if rising else -d)
    return out


def bocpd_curve(y: np.ndarray) -> np.ndarray:
    """Change-point posterior of online BOCPD (float32 torch, as the reference implementation of the paper's runs:
    github.com/hildensia/bayesian_changepoint_detection, MIT)."""
    y = np.asarray(y, dtype=np.float64)
    T = len(y)
    out = np.full(T, -np.inf)
    if T < 2:
        return out
    lam = float(max(BOCPD_LAM_MIN, max(BOCPD_LAM_MIN, T // 2)))
    mu0, beta0 = float(np.mean(y)), max(0.5 * float(np.var(y)), 1e-6)
    f32 = dict(dtype=torch.float32)
    x = torch.tensor(y, **f32)
    alpha, beta = torch.tensor([BOCPD_ALPHA], **f32), torch.tensor([beta0], **f32)
    kappa, mu = torch.tensor([BOCPD_KAPPA], **f32), torch.tensor([mu0], **f32)
    R = torch.zeros(T + 1, T + 1, **f32); R[0, 0] = 1.0
    cp = torch.zeros(T + 1, **f32); cp[0] = 1.0
    for t in range(T):
        xt = x[t]
        scale = torch.sqrt(beta * (kappa + 1) / (alpha * kappa))
        logp = torch.zeros(t + 1, **f32)
        for r in range(t + 1):   # element by element, as the reference (bit-identical predictive densities)
            logp[r] = torch.distributions.StudentT(df=(2 * alpha)[r], loc=mu[r], scale=scale[r]).log_prob(xt)
        pred = torch.exp(logp)
        H = torch.full((t + 1,), 1.0 / lam, **f32)
        R[1:t + 2, t + 1] = R[0:t + 1, t] * pred * (1 - H)
        R[0, t + 1] = torch.sum(R[0:t + 1, t] * pred * H)
        cp[t + 1] = R[0, t + 1].clone()
        tot = torch.sum(R[:, t + 1])
        if tot > 0:
            R[:, t + 1] = R[:, t + 1] / tot
        mu_n = (kappa * mu + xt) / (kappa + 1)
        beta_n = beta + (kappa * (xt - mu) ** 2) / (2.0 * (kappa + 1.0))
        mu = torch.cat([torch.tensor([mu0], **f32), mu_n])
        kappa = torch.cat([torch.tensor([BOCPD_KAPPA], **f32), kappa + 1.0])
        alpha = torch.cat([torch.tensor([BOCPD_ALPHA], **f32), alpha + 0.5])
        beta = torch.cat([torch.tensor([beta0], **f32), beta_n])
    out[1:T] = cp.numpy()[1:T].astype(np.float64)
    return out


def linear_segmentation_curve(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=np.float64)
    T = len(y)
    out = np.full(T, -np.inf)
    if T < 2:
        return out
    sse = lambda v: float(np.sum((v - float(np.mean(v))) ** 2)) if len(v) > 1 else 0.0
    sse1 = sse(y)
    for i in range(1, T):   # split [0, i-1] | [i, T-1]
        out[i] = 1.0 - (sse(y[:i]) + sse(y[i:])) / (sse1 + 1e-12)
    return out


def _curves(method, y, rising):
    if method == "cusum":
        return cusum_curve(y, rising)
    if method == "bocpd":
        return bocpd_curve(y)
    if method == "linear_segmentation":
        return linear_segmentation_curve(y)
    raise ValueError(f"unknown change-point method {method!r}; one of {CHANGE_POINTS}")


# ---------------------------------------------------------------------------- candidates
def boundary_curves(cs: ChangeScan, state: str, method: str, rising: bool, cache: dict | None = None) -> list:
    """Boundary curve of `state` at every location (None for locations with one image)."""
    key = (method, state, rising if method == "cusum" else None)
    if cache is not None and key in cache:
        return cache[key]
    y = cs.curve(state)[0].double().cpu().numpy()                      # full image
    off = np.concatenate([[0], np.cumsum(cs.index.T)])
    out = [_curves(method, y[off[l]:off[l] + T], rising) if T >= 2 else None for l, T in enumerate(cs.index.T)]
    if cache is not None:
        cache[key] = out
    return out


def change_point_candidates(cs: ChangeScan, q, method: str, cache: dict | None = None) -> Candidates:
    """Candidates of one query over the whole Index. `cs` gives the curves (see `scan_for_baselines`); `cache` (a dict)
    reuses the boundary curves of states shared by several queries."""
    if q.kind == "transition":
        GX = boundary_curves(cs, q.before, method, False, cache)
        GY = boundary_curves(cs, q.after, method, True, cache)
    else:
        GM = boundary_curves(cs, q.after if q.kind == "addition" else q.before, method, q.kind == "addition", cache)
    loc, tb, ta, sc = [], [], [], []
    for l, T in enumerate(cs.index.T):
        if T < 2:
            continue
        if q.kind == "transition":
            gx, gy = GX[l], GY[l]
            for ix in range(1, T):
                if not np.isfinite(gx[ix]):
                    continue
                for iy in range(ix, T):
                    if np.isfinite(gy[iy]):
                        loc.append(l); tb.append(ix - 1); ta.append(iy); sc.append(0.5 * (gx[ix] + gy[iy]))
        else:
            g = GM[l]
            for i in range(1, T):
                if np.isfinite(g[i]):
                    loc.append(l); tb.append(i - 1); ta.append(i); sc.append(g[i])
    return Candidates(np.asarray(loc), np.asarray(tb), np.asarray(ta), np.asarray(sc, dtype=np.float64))


def scan_for_baselines(index, device="cpu") -> ChangeScan:
    """A ChangeScan on the full images with centered state embeddings (the curves of the change-point baselines)."""
    return ChangeScan(index, Settings(grid=False), device=device)
