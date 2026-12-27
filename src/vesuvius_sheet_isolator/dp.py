"""Vectorized 1D/2D alternating Viterbi dynamic programming for surface tracking."""

from __future__ import annotations

import numpy as np


def viterbi_1d_batch(
    unary: np.ndarray,
    smooth_weight: float,
    max_step: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Solve batched 1D chain MAP inference with banded quadratic smoothness.

    Parameters
    ----------
    unary : np.ndarray
        Cost volume of shape (S, B, L) where S is the number of discrete depth
        states, B is the batch size (rows), and L is the chain length (cols).
        Lower cost is better.
    smooth_weight : float
        Quadratic pairwise penalty smooth_weight * (s_t - s_{t-1})^2.
    max_step : int
        Maximum allowed state jump |s_t - s_{t-1}| per step.

    Returns
    -------
    path : np.ndarray
        Optimal discrete state indices of shape (B, L), dtype int32.
    min_marginals : np.ndarray
        Forward-backward min-marginal costs of shape (S, B, L), float32.
    """
    S, B, L = unary.shape
    if L == 0 or B == 0:
        return np.empty((B, L), dtype=np.int32), unary.astype(np.float32, copy=True)

    u = np.asarray(unary, dtype=np.float32)
    step = max(1, min(int(max_step), S - 1))
    offsets = np.arange(-step, step + 1, dtype=np.int32)
    penalties = (smooth_weight * (offsets.astype(np.float32) ** 2))[:, None, None]

    states = np.arange(S, dtype=np.int32)[None, :]
    src = states + offsets[:, None]  # (K, S)
    valid = (src >= 0) & (src < S)
    src_clipped = np.clip(src, 0, S - 1)
    inf_mask = np.where(valid, 0.0, np.float32(1e9)).astype(np.float32)[:, :, None]

    fwd = np.empty((S, B, L), dtype=np.float32)
    backptr = np.empty((S, B, L), dtype=np.int16)
    fwd[:, :, 0] = u[:, :, 0]
    backptr[:, :, 0] = np.arange(S, dtype=np.int16)[:, None]

    state_arange = np.arange(S)[:, None]
    for t in range(1, L):
        prev = fwd[:, :, t - 1]
        cand = prev[src_clipped, :] + penalties + inf_mask
        best_k = np.argmin(cand, axis=0)
        best_val = np.take_along_axis(cand, best_k[None, :, :], axis=0)[0]
        fwd[:, :, t] = u[:, :, t] + best_val
        backptr[:, :, t] = src_clipped[best_k, state_arange]

    path = np.empty((B, L), dtype=np.int32)
    path[:, L - 1] = np.argmin(fwd[:, :, L - 1], axis=0)
    batch_idx = np.arange(B)
    for t in range(L - 2, -1, -1):
        path[:, t] = backptr[path[:, t + 1], batch_idx, t + 1]

    bwd = np.zeros((S, B, L), dtype=np.float32)
    for t in range(L - 2, -1, -1):
        nxt = bwd[:, :, t + 1] + u[:, :, t + 1]
        cand = nxt[src_clipped, :] + penalties + inf_mask
        bwd[:, :, t] = np.min(cand, axis=0)

    min_marginals = fwd + bwd
    min_marginals -= np.min(min_marginals, axis=0, keepdims=True)
    return path, min_marginals


def solve_2d_surface_dp(
    unary: np.ndarray,
    smooth_weight: float,
    max_step: int = 3,
    iterations: int = 2,
) -> np.ndarray:
    """Solve 2D spatially regularized surface tracking via alternating Viterbi DP.

    Alternates exact 1D forward-backward min-marginal message passing along
    rows (X) and columns (Y), yielding a globally coherent 2D surface z(y, x).
    """
    if unary.ndim != 3:
        raise ValueError(f"Expected 3D unary cost volume (S, Y, X), got {unary.shape}")

    S, Y, X = unary.shape
    if S == 1:
        return np.zeros((Y, X), dtype=np.int32)

    base = np.asarray(unary, dtype=np.float32)
    msg_x = np.zeros_like(base)
    msg_y = np.zeros_like(base)

    for _ in range(max(1, int(iterations))):
        _, mm_x = viterbi_1d_batch(base + msg_y, smooth_weight=smooth_weight, max_step=max_step)
        new_msg_x = mm_x - (base + msg_y)
        new_msg_x -= np.min(new_msg_x, axis=0, keepdims=True)
        msg_x = 0.5 * msg_x + 0.5 * new_msg_x

        combined_y = np.transpose(base + msg_x, (0, 2, 1))
        _, mm_y_t = viterbi_1d_batch(combined_y, smooth_weight=smooth_weight, max_step=max_step)
        mm_y = np.transpose(mm_y_t, (0, 2, 1))
        new_msg_y = mm_y - (base + msg_x)
        new_msg_y -= np.min(new_msg_y, axis=0, keepdims=True)
        msg_y = 0.5 * msg_y + 0.5 * new_msg_y

    surface, _ = viterbi_1d_batch(base + msg_y, smooth_weight=smooth_weight, max_step=max_step)
    return surface
