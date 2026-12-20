# =============================================================================
# DSP Feature Extraction Module
# Voice Gender Detection Project
# =============================================================================
#
# Dependencies (already installed with Task 1):
#   pip install numpy librosa
#
# This module accepts a preprocessed audio signal (from audio_input.py) and
# returns a compact feature vector suitable for gender classification.
# =============================================================================

from __future__ import annotations

import logging
from typing import Dict, Tuple

import librosa
import numpy as np

from audio_input import pre_emphasis

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Human voice fundamental frequency bounds (Hz).
# Female voices typically range ~165–255 Hz; male voices ~85–180 Hz.
# We use a wider window to avoid clipping edge cases.
F0_MIN_HZ: float = 65.0
F0_MAX_HZ: float = 300.0

# Number of MFCCs to extract (13 is the standard for speech tasks).
N_MFCC: int = 13


# ---------------------------------------------------------------------------
# 1. Fundamental Frequency (F0 / Pitch) Extraction
# ---------------------------------------------------------------------------

def _extract_f0(audio: np.ndarray, sr: int) -> Tuple[float, float, float]:
    """Estimate the fundamental frequency (F0) using pYIN.

    pYIN is a probabilistic variant of the YIN algorithm that provides
    per-frame voicing probabilities, making it robust to unvoiced
    segments and background noise.

    Parameters
    ----------
    audio : np.ndarray
        1-D float32 preprocessed audio signal.
    sr : int
        Sample rate in Hz.

    Returns
    -------
    tuple of (mean_f0, median_f0, std_f0)
        Statistics computed only over *voiced* frames (NaN frames are
        excluded).  If no voiced frames are detected, all three values
        are returned as 0.0.
    """
    f0, voiced_flag, voiced_probs = librosa.pyin(
        audio,
        fmin=F0_MIN_HZ,
        fmax=F0_MAX_HZ,
        sr=sr,
    )

    # Keep only voiced frames (pyin returns NaN for unvoiced frames).
    voiced_f0 = f0[~np.isnan(f0)]

    if len(voiced_f0) == 0:
        logger.warning(
            "No voiced frames detected — F0 features will be zero. "
            "The audio may be silent or entirely unvoiced."
        )
        return 0.0, 0.0, 0.0

    mean_f0 = float(np.mean(voiced_f0))
    median_f0 = float(np.median(voiced_f0))
    std_f0 = float(np.std(voiced_f0))

    logger.info(
        "F0 — mean: %.1f Hz, median: %.1f Hz, std: %.1f Hz "
        "(%d/%d voiced frames)",
        mean_f0, median_f0, std_f0, len(voiced_f0), len(f0),
    )
    return mean_f0, median_f0, std_f0


# ---------------------------------------------------------------------------
# 2. Timbral & Spectral Feature Extraction
# ---------------------------------------------------------------------------

def _extract_mfccs(audio: np.ndarray, sr: int) -> np.ndarray:
    """Extract Mel-Frequency Cepstral Coefficients (MFCCs).

    MFCCs capture the short-term spectral envelope of speech and are
    the most widely used features in speech and speaker recognition.

    Parameters
    ----------
    audio : np.ndarray
        1-D float32 preprocessed audio signal.
    sr : int
        Sample rate in Hz.

    Returns
    -------
    np.ndarray
        1-D array of shape ``(N_MFCC,)`` containing the time-averaged
        value of each coefficient.
    """
    mfccs = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=N_MFCC)
    # mfccs shape: (N_MFCC, n_frames) → average across time
    mfccs_mean = np.mean(mfccs, axis=1)

    logger.info("MFCCs — extracted %d coefficients (averaged over %d frames).",
                N_MFCC, mfccs.shape[1])
    return mfccs_mean


def _extract_spectral_centroid(audio: np.ndarray, sr: int) -> float:
    """Compute the mean spectral centroid.

    The spectral centroid indicates the "centre of mass" of the
    spectrum.  Higher values correspond to brighter, higher-pitched
    timbres — female voices tend to have a higher spectral centroid
    than male voices.

    Parameters
    ----------
    audio : np.ndarray
        1-D float32 preprocessed audio signal.
    sr : int
        Sample rate in Hz.

    Returns
    -------
    float
        Mean spectral centroid in Hz.
    """
    centroid = librosa.feature.spectral_centroid(y=audio, sr=sr)  # (1, n_frames)
    mean_centroid = float(np.mean(centroid))

    logger.info("Spectral Centroid — mean: %.1f Hz.", mean_centroid)
    return mean_centroid


def _extract_zcr(audio: np.ndarray) -> float:
    """Compute the mean Zero Crossing Rate (ZCR).

    ZCR measures how often the signal changes sign per frame.  Voiced
    speech (especially lower-pitched male speech) has a lower ZCR than
    higher-pitched or breathy speech.

    Parameters
    ----------
    audio : np.ndarray
        1-D float32 preprocessed audio signal.

    Returns
    -------
    float
        Mean zero crossing rate (proportion of sign changes per frame).
    """
    zcr = librosa.feature.zero_crossing_rate(y=audio)  # (1, n_frames)
    mean_zcr = float(np.mean(zcr))

    logger.info("ZCR — mean: %.4f.", mean_zcr)
    return mean_zcr


# ---------------------------------------------------------------------------
# 3. Public API — Feature Vector Assembly
# ---------------------------------------------------------------------------

def extract_features(audio: np.ndarray, sr: int) -> np.ndarray:
    """Extract a complete feature vector from a preprocessed audio signal.

    The returned vector concatenates all individual features in a fixed
    order, ready for downstream classification.

    Feature vector layout (16 elements)
    ------------------------------------
    Index   Feature
    -----   -------
    0       Mean F0 (Hz)
    1       Median F0 (Hz)
    2       Std-dev F0 (Hz)
    3–15    Mean MFCCs 1–13
    16      Mean Spectral Centroid (Hz)
    17      Mean Zero Crossing Rate

    Parameters
    ----------
    audio : np.ndarray
        1-D float32 preprocessed audio signal (from ``audio_input.preprocess``).
    sr : int
        Sample rate in Hz.

    Returns
    -------
    np.ndarray
        1-D float64 array of shape ``(18,)`` containing all features.

    Raises
    ------
    ValueError
        If the audio array is empty or has the wrong number of dimensions.

    Examples
    --------
    >>> from audio_input import load_audio_file
    >>> audio = load_audio_file("sample.wav", sr=22050)
    >>> features = extract_features(audio, sr=22050)
    >>> features.shape
    (18,)
    """
    # --- input validation ---------------------------------------------------
    if audio.ndim != 1:
        raise ValueError(
            f"Expected a 1-D audio array, got shape {audio.shape}."
        )
    if len(audio) == 0:
        raise ValueError("Audio array is empty — nothing to extract.")

    logger.info(
        "Extracting features from %d samples (%.2f s) …",
        len(audio), len(audio) / sr,
    )

    # --- individual feature groups ------------------------------------------
    # F0 estimation uses the raw normalised signal — pre-emphasis would
    # boost harmonics and cause pyin to lock onto 2×F0.
    mean_f0, median_f0, std_f0 = _extract_f0(audio, sr)

    # MFCC and spectral features benefit from pre-emphasis (flattens
    # the speech spectrum, improving cepstral / spectral estimates).
    audio_pe = pre_emphasis(audio).astype(np.float32)
    mfccs_mean = _extract_mfccs(audio_pe, sr)
    spectral_centroid = _extract_spectral_centroid(audio_pe, sr)
    zcr = _extract_zcr(audio_pe)

    # --- assemble into a single vector -------------------------------------
    feature_vector = np.concatenate([
        np.array([mean_f0, median_f0, std_f0]),   # 3 values
        mfccs_mean,                                 # 13 values
        np.array([spectral_centroid, zcr]),         # 2 values
    ])  # total: 18 features

    logger.info("Feature vector assembled — shape: %s.", feature_vector.shape)
    return feature_vector


def get_feature_names() -> list[str]:
    """Return human-readable labels matching the feature vector layout.

    Useful for inspection, debugging, and building DataFrames.

    Returns
    -------
    list[str]
        A list of 18 feature-name strings in the same order as the
        vector returned by :func:`extract_features`.
    """
    names = ["mean_f0", "median_f0", "std_f0"]
    names += [f"mfcc_{i+1}" for i in range(N_MFCC)]
    names += ["spectral_centroid", "zcr"]
    return names


# ---------------------------------------------------------------------------
# Quick smoke-test when run directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    import sys

    # Try loading a file via the Task-1 module, or fall back to a synthetic tone.
    if len(sys.argv) > 1:
        from audio_input import load_audio_file
        audio = load_audio_file(sys.argv[1], sr=22050)
        sr = 22050
    else:
        print("No audio file provided — using a synthetic 440 Hz tone.\n")
        sr = 22050
        t = np.linspace(0, 2.0, sr * 2, endpoint=False)
        audio = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    features = extract_features(audio, sr)
    names = get_feature_names()

    print("\n=== Extracted Feature Vector ===")
    print(f"  Shape: {features.shape}")
    print(f"  Dtype: {features.dtype}\n")
    for name, value in zip(names, features):
        print(f"  {name:>20s} : {value:12.4f}")
