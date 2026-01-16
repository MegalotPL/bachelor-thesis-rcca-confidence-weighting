# -*- coding: utf-8 -*-
"""
EEG loading and preprocessing utilities.

Includes:
- Trial-wise filtering helpers (notch + bandpass)
- Fixed-window trial segmentation
- MATLAB-block loader for legacy exported trials
- Continuous-signal preprocessing loader following the official pipeline described by
  Thielen et al. (2023) for the corresponding dataset (credited in docstrings)
"""

from __future__ import annotations

import glob
import os
from dataclasses import dataclass
from typing import List, Sequence, Tuple

import h5py
import mne
import numpy as np
import scipy.io as sio
from mne.filter import filter_data, notch_filter


ArrayF = np.ndarray


def filter_trials_notch_bandpass(
    X: ArrayF,
    fs: float,
    l_freq: float = 6.0,
    h_freq: float = 50.0,
    notch_freq: float = 50.0,
) -> ArrayF:
    """
    Apply notch + bandpass filtering independently per trial.

    Parameters
    ----------
    X
        EEG array of shape (n_trials, n_channels, n_samples).
    fs
        Sampling frequency in Hz.
    l_freq, h_freq
        Bandpass cutoffs in Hz.
    notch_freq
        Line-noise notch frequency in Hz (typically 50 or 60).

    Returns
    -------
    X_filt
        Filtered EEG array with the same shape as X.
    """
    X = np.asarray(X, dtype=np.float64)
    X_filt = np.empty_like(X)

    for i in range(X.shape[0]):
        trial = X[i]  # (channels, samples)
        trial = notch_filter(trial, Fs=fs, freqs=[notch_freq], verbose=False)
        trial = filter_data(trial, sfreq=fs, l_freq=l_freq, h_freq=h_freq, verbose=False)
        X_filt[i] = trial

    return X_filt


def segment_trials_fixed_window(
    X: ArrayF,
    y: ArrayF,
    fs: float,
    window_s: float = 6.0,
) -> Tuple[ArrayF, ArrayF]:
    """
    Split trials into non-overlapping fixed-length windows.

    Parameters
    ----------
    X
        EEG array of shape (n_trials, n_channels, n_samples).
    y
        Labels array of shape (n_trials,).
    fs
        Sampling frequency in Hz.
    window_s
        Window length in seconds.

    Returns
    -------
    X_out, y_out
        Segmented EEG windows of shape (n_windows_total, n_channels, window_samples)
        and corresponding labels of shape (n_windows_total,).
    """
    X = np.asarray(X)
    y = np.asarray(y)
    win_len = int(round(window_s * fs))
    if win_len <= 0:
        raise ValueError("window_s must yield at least 1 sample.")

    X_cut: List[ArrayF] = []
    y_cut: List[int] = []

    for trial, label in zip(X, y):
        n_samples = int(trial.shape[1])
        n_windows = n_samples // win_len
        for i in range(n_windows):
            start = i * win_len
            stop = start + win_len
            X_cut.append(trial[:, start:stop])
            y_cut.append(int(label))

    return np.asarray(X_cut), np.asarray(y_cut)


def _load_mat_variable(path: str, key: str = "v") -> ArrayF:
    """Load a variable from an HDF5-backed MATLAB .mat file."""
    with h5py.File(path, "r") as f:
        return np.array(f[key])


def load_legacy_mat_block(
    block_dir: str,
    codes_path: str,
) -> Tuple[ArrayF, ArrayF, ArrayF, int, int]:
    """
    Load trials/labels/config from a legacy MATLAB-exported block directory.

    Parameters
    ----------
    block_dir
        Directory containing traintrials.mat, trainlabels.mat, cfg.mat.
    codes_path
        Path to the stimulus codebook .mat file.

    Returns
    -------
    X, y, V, fs, fr
        X: EEG of shape (n_trials, n_channels, n_samples)
        y: labels of shape (n_trials,) (int)
        V: upsampled stimulus codes to fs (uint8), shape (n_classes, n_samples_code)
        fs: sampling frequency (Hz)
        fr: stimulation refresh rate (Hz)
    """
    X = _load_mat_variable(os.path.join(block_dir, "traintrials.mat"))  # (trials, samples, channels)
    X = np.transpose(X, (0, 2, 1))  # -> (trials, channels, samples)

    y = _load_mat_variable(os.path.join(block_dir, "trainlabels.mat")).squeeze().astype(np.int64)

    with h5py.File(os.path.join(block_dir, "cfg.mat"), "r") as f:
        fs = int(np.array(f["v"]["main"]["fs"][()]).squeeze())
        fr = int(np.array(f["v"]["stimulation"]["rate"][()]).squeeze())

    V_raw = sio.loadmat(codes_path)["codes"].T  # codebook at fr
    V = upsample_codebook(V_raw, fs=fs, fr=fr)

    return X, y, V, fs, fr


def upsample_codebook(V: ArrayF, fs: int, fr: int) -> ArrayF:
    """
    Upsample a stimulus codebook from refresh rate fr to sampling frequency fs.

    Parameters
    ----------
    V
        Codebook at fr, shape (n_classes, n_code_samples_at_fr).
    fs
        Target sampling frequency (Hz).
    fr
        Code refresh rate (Hz).

    Returns
    -------
    V_up
        Upsampled codebook (uint8), shape (n_classes, n_code_samples_at_fs).
    """
    if fs % fr != 0:
        raise ValueError(f"fs ({fs}) must be divisible by fr ({fr}) for repeat-based upsampling.")
    rep = fs // fr
    return np.repeat(V, rep, axis=1).astype("uint8")


def find_trial_onsets(events: ArrayF, sfreq: float) -> ArrayF:
    """
    Infer trial onset events from a dense event stream by detecting inter-event gaps.

    Parameters
    ----------
    events
        MNE-style events array of shape (n_events, 3).
    sfreq
        Sampling frequency of the recording.

    Returns
    -------
    onsets
        Events array containing only inferred trial onsets.
    """
    if events.shape[0] == 0:
        raise ValueError("No events found in recording.")

    diffs = np.diff(events[:, 0])
    cond = np.logical_or(diffs < 1.8 * sfreq, diffs > 2.4 * sfreq)
    idx = np.concatenate(([0], 1 + np.where(cond)[0]))
    return events[idx, :]


@dataclass(frozen=True)
class ContinuousPreprocConfig:
    """
    Configuration for continuous-signal preprocessing and epoch extraction.

    This follows the official approach described in Thielen et al. (2023):
    notch + bandpass on continuous recordings, then epoching with a pre-buffer, then resampling.
    """

    hp: float = 6.0
    lp: float = 50.0
    fs_target: int = 180
    fr: int = 60
    tmin: float = 0.0
    tmax: float = 31.5 + 0.5
    prebuffer_s: float = 0.5
    notch_hz: float = 50.0
    blocks: Sequence[str] = ("block_1", "block_2", "block_3", "block_4", "block_5")
    codebook_relpath: str = os.path.join("resources", "mgold_61_6521_flip_balanced_20.mat")


def load_subject_continuous_preprocessed(
    subject: str,
    data_dir: str = "data",
    cfg: ContinuousPreprocConfig = ContinuousPreprocConfig(),
    verbose: bool = True,
) -> Tuple[ArrayF, ArrayF, ArrayF, int, int]:
    """
    Load and preprocess one subject using continuous-signal filtering and epoching.

    Parameters
    ----------
    subject
        Subject ID, e.g. "sub-01".
    data_dir
        Root directory containing the dataset structure.
    cfg
        Continuous preprocessing configuration.
    verbose
        If True, print basic progress and shapes.

    Returns
    -------
    X, y, V, fs, fr
        X: epochs array (n_trials, n_channels, n_samples) float32
        y: labels array (n_trials,) uint8 (0-indexed)
        V: upsampled codebook (n_classes, n_code_samples_at_fs) uint8
        fs: target sampling frequency
        fr: stimulation refresh rate

    References
    ----------
    Thielen et al. (2023): Official dataset preprocessing strategy (continuous filtering + buffered epoching).
    """
    fs = int(cfg.fs_target)
    fr = int(cfg.fr)

    codes_path = os.path.join(data_dir, cfg.codebook_relpath)
    V_raw = sio.loadmat(codes_path)["codes"].T
    V = upsample_codebook(V_raw, fs=fs, fr=fr)

    if verbose:
        print(f"Preprocessing {subject} (hp={cfg.hp}, lp={cfg.lp}, fs={fs})...")

    epochs_all: List[mne.Epochs] = []
    labels_all: List[ArrayF] = []

    for block in cfg.blocks:
        gdf_pattern = os.path.join(
            data_dir, "offline", subject, block, f"{subject}_*_{block}_main_eeg.gdf"
        )
        files = glob.glob(gdf_pattern)
        if len(files) != 1:
            raise FileNotFoundError(
                f"Expected 1 GDF for {subject}/{block}, found {len(files)}: {files}"
            )
        gdf_path = files[0]

        raw = mne.io.read_raw_gdf(gdf_path, stim_channel="status", preload=True, verbose=False)
        events = mne.find_events(raw, verbose=False)
        onsets = find_trial_onsets(events, sfreq=float(raw.info["sfreq"]))

        raw.notch_filter(
            freqs=np.arange(cfg.notch_hz, raw.info["sfreq"] / 2.0, cfg.notch_hz),
            verbose=False,
        )
        raw.filter(l_freq=cfg.hp, h_freq=cfg.lp, verbose=False)

        epo = mne.Epochs(
            raw,
            events=onsets,
            tmin=cfg.tmin - cfg.prebuffer_s,
            tmax=cfg.tmax,
            baseline=None,
            picks="eeg",
            preload=True,
            verbose=False,
        )
        epo.resample(fs, verbose=False)
        epochs_all.append(epo)

        lab_path = os.path.join(data_dir, "offline", subject, block, "trainlabels.mat")
        with h5py.File(lab_path, "r") as f:
            lab = np.array(f["v"]).squeeze().astype(np.int64) - 1
        if np.any(lab < 0):
            raise ValueError(f"Labels underflow after 0-indexing in {lab_path}.")
        labels_all.append(lab.astype(np.uint8))

    X = mne.concatenate_epochs(epochs_all, verbose=False).get_data(tmin=cfg.tmin, tmax=cfg.tmax).astype("float32")
    y = np.concatenate(labels_all).astype("uint8")

    if verbose:
        print(f"  X shape: {X.shape}, y shape: {y.shape}, V shape: {V.shape}, fs={fs}, fr={fr}")

    return X, y, V, fs, fr