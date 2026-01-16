# -*- coding: utf-8 -*-
"""
Weighted-cumulative rCCA

This script:
- loads data via `preprocessing.py`
- evaluates all 30 subjects
- uses fixed cutoffs (in seconds) converted to sample counts
- prints accuracy per cutoff per subject

It supports two running covariance regimes controlled by the environment variable:
    covariance_update = "cumulative" (default) or "instantaneous"
"""

from __future__ import annotations

import os
import sys
from copy import deepcopy
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import numpy as np
import pyntbci
from pyntbci.utilities import correlation, encoding_matrix, event_matrix


def _import_loader() -> None:
    """Ensure the preprocessing loader is importable from ../scripts."""
    here = os.path.dirname(__file__)
    scripts_dir = os.path.abspath(os.path.join(here, "..", "scripts"))
    if scripts_dir not in sys.path:
        sys.path.append(scripts_dir)


_import_loader()
from preprocessing import load_subject_continuous_preprocessed


@dataclass(frozen=True)
class Config:
    """Configuration parameters for the evaluation run."""

    iti: float = 1.0
    transient_size_s: float = 0.3
    onset_event: bool = True
    covariance_update: str = "cumulative"
    data_dir: str = "data"

    alpha_min: float = 0.02
    alpha_max: float = 1.0
    alpha_gamma: float = 1.0
    tau_base: float = 0.35
    tau_min: float = 0.12
    tau_ref_s: float = 4.2


def subjects_default() -> List[str]:
    """Return the standard Thielen2023 subject IDs."""
    return [f"sub-{i:02d}" for i in range(1, 31)]


def cutoffs_seconds_default() -> np.ndarray:
    """Return cutoffs in seconds matching the rCCA runner convention."""
    return np.concatenate(
        [
            np.arange(1.05, 10.5 + 1e-9, 1.05),
            np.arange(12.6, 31.5 + 1e-9, 2.1),
        ]
    )


def is_cumulative(mode: str) -> bool:
    """Interpret covariance update regime."""
    return mode != "instantaneous"


def margin_to_alpha(
    margin: float,
    cutoff_samples: int,
    fs: float,
    cfg: Config,
) -> float:
    """
    Map a class margin to an EMA blending factor alpha in [alpha_min, alpha_max].

    The threshold tau increases with cutoff duration (in seconds), making it easier to
    hit full blending early and more conservative later.
    """
    m = float(np.clip(margin, 0.0, 1.0))
    cutoff_s = float(cutoff_samples) / float(fs)
    tau_eff = max(cfg.tau_min, cfg.tau_base * (cutoff_s / cfg.tau_ref_s))

    if m >= tau_eff:
        return cfg.alpha_max

    r = (m / tau_eff) ** cfg.alpha_gamma
    return float(cfg.alpha_min + (cfg.alpha_max - cfg.alpha_min) * r)


def _outer(delta_row: np.ndarray) -> np.ndarray:
    """Compute outer product for a row-vector of shape (1, F)."""
    return delta_row.T @ delta_row


def blend_mean_cov(
    mu0: np.ndarray | None,
    sig0: np.ndarray | None,
    mu1: np.ndarray | None,
    sig1: np.ndarray | None,
    alpha: float,
) -> Tuple[np.ndarray | None, np.ndarray | None]:
    """
    Blend (mu0, sig0) with (mu1, sig1) using EMA and between-mean correction.

    mu are row-vectors (1, F). sig are (F, F). Returns PSD-preserving blended covariance.
    """
    if mu0 is None or sig0 is None:
        return (None if mu1 is None else mu1.copy(), None if sig1 is None else sig1.copy())
    if mu1 is None or sig1 is None:
        return mu0.copy(), sig0.copy()

    mu_new = (1.0 - alpha) * mu0 + alpha * mu1
    d = (mu0 - mu1)
    sig_new = (1.0 - alpha) * sig0 + alpha * sig1 + alpha * (1.0 - alpha) * _outer(d)
    return mu_new, sig_new


def slice_cov_blocks(cov_xy: np.ndarray | None, fx: int) -> Tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """
    Slice a full covariance matrix into Cxx, Cxy, Cyy blocks.

    If cov_xy is rectangular, treat it as cross-covariance (Cxy) only.
    """
    if cov_xy is None:
        return None, None, None

    if cov_xy.ndim == 2 and cov_xy.shape[0] == cov_xy.shape[1]:
        cxx = cov_xy[:fx, :fx]
        cxy = cov_xy[:fx, fx:]
        cyy = cov_xy[fx:, fx:]
        return cxx, cxy, cyy

    return None, cov_xy, None


def blend_cca_states(
    prev_cca: pyntbci.transformers.CCA,
    curr_cca: pyntbci.transformers.CCA,
    alpha: float,
    n_obs: int,
) -> pyntbci.transformers.CCA:
    """
    Blend a shared pre-trial CCA state with the winning post-fit CCA state.

    Produces a new CCA instance with blended running statistics. Ensures cov_xy_ is
    a full square covariance if possible.
    """
    out = deepcopy(curr_cca)

    mu1x = getattr(curr_cca, "avg_x_", None)
    mu1y = getattr(curr_cca, "avg_y_", None)
    fx = int(mu1x.shape[1]) if mu1x is not None else int(getattr(curr_cca, "cov_x_", np.zeros((0, 0))).shape[0])
    fy = int(mu1y.shape[1]) if mu1y is not None else int(getattr(curr_cca, "cov_y_", np.zeros((0, 0))).shape[0])

    prev_cov_full = getattr(prev_cca, "cov_xy_", None)
    curr_cov_full = getattr(curr_cca, "cov_xy_", None)

    prev_cxx_full, prev_cxy, prev_cyy_full = slice_cov_blocks(prev_cov_full, fx)
    curr_cxx_full, curr_cxy, curr_cyy_full = slice_cov_blocks(curr_cov_full, fx)

    prev_cxx = getattr(prev_cca, "cov_x_", None) if getattr(prev_cca, "cov_x_", None) is not None else prev_cxx_full
    prev_cyy = getattr(prev_cca, "cov_y_", None) if getattr(prev_cca, "cov_y_", None) is not None else prev_cyy_full
    curr_cxx = getattr(curr_cca, "cov_x_", None) if getattr(curr_cca, "cov_x_", None) is not None else curr_cxx_full
    curr_cyy = getattr(curr_cca, "cov_y_", None) if getattr(curr_cca, "cov_y_", None) is not None else curr_cyy_full

    prev_mu_x = getattr(prev_cca, "avg_x_", None)
    prev_mu_y = getattr(prev_cca, "avg_y_", None)
    curr_mu_x = mu1x
    curr_mu_y = mu1y

    out.avg_x_, out.cov_x_ = blend_mean_cov(prev_mu_x, prev_cxx, curr_mu_x, curr_cxx, alpha)
    out.avg_y_, out.cov_y_ = blend_mean_cov(prev_mu_y, prev_cyy, curr_mu_y, curr_cyy, alpha)

    if prev_cxy is None and prev_cov_full is not None and prev_cov_full.ndim == 2 and prev_cov_full.shape[0] == prev_cov_full.shape[1]:
        prev_cxy = prev_cov_full[:fx, fx:]
    if curr_cxy is None and curr_cov_full is not None and curr_cov_full.ndim == 2 and curr_cov_full.shape[0] == curr_cov_full.shape[1]:
        curr_cxy = curr_cov_full[:fx, fx:]

    if (
        prev_cxy is None
        or curr_cxy is None
        or prev_mu_x is None
        or curr_mu_x is None
        or prev_mu_y is None
        or curr_mu_y is None
    ):
        cxy_new = curr_cxy if curr_cxy is not None else prev_cxy
    else:
        dx = (prev_mu_x - curr_mu_x)
        dy = (prev_mu_y - curr_mu_y)
        cxy_new = (1.0 - alpha) * prev_cxy + alpha * curr_cxy + alpha * (1.0 - alpha) * (dx.T @ dy)

    if out.cov_x_ is not None and out.cov_y_ is not None and cxy_new is not None:
        out.cov_xy_ = np.block([[out.cov_x_, cxy_new], [cxy_new.T, out.cov_y_]])
    else:
        out.cov_xy_ = curr_cov_full if curr_cov_full is not None else prev_cov_full

    if out.avg_x_ is not None and out.avg_y_ is not None:
        out.avg_xy_ = np.concatenate([out.avg_x_, out.avg_y_], axis=1)
    else:
        out.avg_xy_ = getattr(curr_cca, "avg_xy_", None) if getattr(curr_cca, "avg_xy_", None) is not None else getattr(prev_cca, "avg_xy_", None)

    def _step(n_prev: int) -> int:
        try:
            return int(n_prev + round(alpha * n_obs))
        except Exception:
            return int(n_prev)

    out.n_x_ = _step(int(getattr(prev_cca, "n_x_", 0)))
    out.n_y_ = _step(int(getattr(prev_cca, "n_y_", 0)))
    out.n_xy_ = _step(int(getattr(prev_cca, "n_xy_", 0)))

    return out


def build_reconvolution(V: np.ndarray, fs: float, cfg: Config) -> np.ndarray:
    """
    Build reconvolution encoding tensor M_all.

    Returns:
        M_all: ndarray of shape (n_classes, n_features, code_len)
    """
    events, _ = event_matrix(V, event="dur", onset_event=cfg.onset_event)
    encoding_len = int(round(cfg.transient_size_s * fs))
    return encoding_matrix(events, length=encoding_len)


def build_design_matrices(M_all: np.ndarray, cutoff_samples: int) -> List[np.ndarray]:
    """
    Tile per-class encoding to a full-length design matrix at a given cutoff.

    Returns:
        A list of length n_classes where each element has shape (cutoff_samples, n_features).
    """
    n_classes, n_features, code_len = M_all.shape
    reps = int(np.ceil(cutoff_samples / code_len))
    designs: List[np.ndarray] = []
    for c in range(n_classes):
        m_code = M_all[c]
        m_full = np.tile(m_code, (1, reps))[:, :cutoff_samples].T
        if m_full.shape != (cutoff_samples, n_features):
            raise ValueError(f"Unexpected design shape {m_full.shape}, expected {(cutoff_samples, n_features)}")
        designs.append(m_full)
    return designs


def decode_subject(
    subject: str,
    cutoffs_samples: Sequence[int],
    cfg: Config,
) -> List[float]:
    """
    Run zero-training CCA decoding for one subject over all cutoffs.

    Returns:
        A list of accuracies aligned with cutoffs_samples.
    """
    X_all, y_all, V, fs, _fr = load_subject_continuous_preprocessed(subject, data_dir=cfg.data_dir)
    X_epochs = X_all
    y_epochs = y_all

    n_trials, _n_channels, _n_samples = X_epochs.shape
    n_classes = int(V.shape[0])

    M_all = build_reconvolution(V, fs, cfg)
    cumulative = is_cumulative(cfg.covariance_update)

    accuracies: List[float] = []

    for cutoff in cutoffs_samples:
        cutoff = int(cutoff)
        ccas = [pyntbci.transformers.CCA(n_components=1, running=cumulative) for _ in range(n_classes)]
        y_hat = np.zeros(n_trials, dtype=np.uint8)

        designs = build_design_matrices(M_all, cutoff)

        for i_trial in range(n_trials):
            X_t = X_epochs[i_trial, :, :cutoff].T
            cca_prev = deepcopy(ccas[0])
            n_obs = int(X_t.shape[0])

            rho = np.zeros(n_classes, dtype=np.float64)
            for i_class in range(n_classes):
                M_full = designs[i_class]
                ccas[i_class].fit(X_t, M_full)
                x, t = ccas[i_class].transform(X_t, M_full)
                rho[i_class] = float(correlation(x.T, t.T)[0, 0])

            winner = int(np.argmax(rho))
            y_hat[i_trial] = np.uint8(winner)

            if n_classes > 1:
                top2 = np.partition(rho, -2)[-2:]
                second = float(np.min(top2))
            else:
                second = 0.0

            margin = float(rho[winner] - second)
            alpha = margin_to_alpha(margin, cutoff_samples=cutoff, fs=float(fs), cfg=cfg)

            blended = blend_cca_states(cca_prev, ccas[winner], alpha=alpha, n_obs=n_obs)
            ccas = [deepcopy(blended) for _ in range(n_classes)]

        acc = float(np.mean(y_hat == y_epochs))
        accuracies.append(acc)
        print(f"  Cutoff {cutoff / float(fs):.1f}s: accuracy={acc:.3f}")

    return accuracies


def main() -> None:
    """Entry point for running all-subject evaluation."""
    cfg = Config(covariance_update=os.getenv("covariance_update", "cumulative"))

    cutoffs_sec = cutoffs_seconds_default()
    all_acc: List[List[float]] = []

    for subject in subjects_default():
        print(f"\nProcessing {subject}...")
        X_all, _y_all, _V, fs, _fr = load_subject_continuous_preprocessed(subject, data_dir=cfg.data_dir)
        _ = X_all
        cutoffs_samples = (cutoffs_sec * float(fs)).astype(int)
        subject_acc = decode_subject(subject, cutoffs_samples=cutoffs_samples, cfg=cfg)
        all_acc.append(subject_acc)

    all_subject_accuracies = np.array(all_acc, dtype=np.float64)
    _ = all_subject_accuracies


if __name__ == "__main__":
    main()
