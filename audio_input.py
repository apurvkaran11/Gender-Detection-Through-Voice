# =============================================================================
# Audio Input & Preprocessing Module
# Voice Gender Detection Project
# =============================================================================
#
# Required pip packages:
#   pip install sounddevice numpy librosa soundfile
#
# Optional (for MP3 support with librosa):
#   pip install ffmpeg-python
#   — or ensure ffmpeg is on your system PATH.
# =============================================================================

from __future__ import annotations

import logging
from pathlib import Path
from typing import Tuple

import numpy as np

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 1. Live Microphone Recording
# ---------------------------------------------------------------------------

def record_from_mic(duration: float = 3, sr: int = 22050) -> np.ndarray:
    """Record mono audio from the default microphone.

    Parameters
    ----------
    duration : float
        Recording length in seconds (default 3 s).
    sr : int
        Sampling rate in Hz (default 22 050 Hz).

    Returns
    -------
    np.ndarray
        1-D float32 array of shape ``(n_samples,)`` containing the
        recorded audio, already preprocessed (normalised + pre-emphasis).

    Raises
    ------
    RuntimeError
        If no input device is available or the recording fails for
        any other reason.
    """
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "The 'sounddevice' package is required for microphone recording. "
            "Install it with: pip install sounddevice"
        ) from exc

    # --- verify that an input device exists --------------------------------
    try:
        device_info = sd.query_devices(kind="input")
        logger.info("Using input device: %s", device_info["name"])
    except sd.PortAudioError as exc:
        raise RuntimeError(
            "No microphone found. Please connect a microphone and try again."
        ) from exc

    # --- record -------------------------------------------------------------
    logger.info("Recording for %.1f s at %d Hz …", duration, sr)
    try:
        audio = sd.rec(
            frames=int(duration * sr),
            samplerate=sr,
            channels=1,
            dtype="float32",
        )
        sd.wait()  # block until the recording is finished
    except sd.PortAudioError as exc:
        raise RuntimeError(f"Recording failed: {exc}") from exc

    audio = audio.flatten()  # (n_samples, 1) → (n_samples,)
    logger.info("Recorded %d samples (%.2f s).", len(audio), len(audio) / sr)

    return preprocess(audio)


# ---------------------------------------------------------------------------
# 2. File Loading
# ---------------------------------------------------------------------------

def load_audio_file(file_path: str | Path, sr: int = 22050) -> np.ndarray:
    """Load a .wav or .mp3 file and resample to a uniform rate.

    Parameters
    ----------
    file_path : str or Path
        Path to the audio file (.wav or .mp3).
    sr : int
        Target sampling rate in Hz (default 22 050 Hz).  The audio is
        automatically resampled by ``librosa`` if the file's native rate
        differs.

    Returns
    -------
    np.ndarray
        1-D float32 array of shape ``(n_samples,)`` containing the
        loaded audio, already preprocessed (normalised + pre-emphasis).

    Raises
    ------
    FileNotFoundError
        If *file_path* does not exist.
    ValueError
        If the file extension is not ``.wav`` or ``.mp3``.
    RuntimeError
        If librosa fails to decode the file.
    """
    try:
        import librosa
    except ImportError as exc:
        raise RuntimeError(
            "The 'librosa' package is required for file loading. "
            "Install it with: pip install librosa soundfile"
        ) from exc

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")

    allowed_extensions = {".wav", ".mp3"}
    if path.suffix.lower() not in allowed_extensions:
        raise ValueError(
            f"Unsupported file format '{path.suffix}'. "
            f"Expected one of: {', '.join(sorted(allowed_extensions))}"
        )

    logger.info("Loading '%s' (target sr=%d Hz) …", path.name, sr)

    try:
        audio, _ = librosa.load(str(path), sr=sr, mono=True)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to decode '{path.name}': {exc}"
        ) from exc

    logger.info("Loaded %d samples (%.2f s).", len(audio), len(audio) / sr)

    return preprocess(audio)


# ---------------------------------------------------------------------------
# 3. Preprocessing
# ---------------------------------------------------------------------------

def _normalize(audio: np.ndarray) -> np.ndarray:
    """Peak-normalise audio to the range [-1.0, 1.0].

    If the signal is silent (all zeros), it is returned unchanged to
    avoid division by zero.
    """
    peak = np.max(np.abs(audio))
    if peak == 0:
        logger.warning("Audio signal is silent — skipping normalisation.")
        return audio
    return audio / peak


def pre_emphasis(audio: np.ndarray, coeff: float = 0.97) -> np.ndarray:
    """Apply a first-order pre-emphasis filter.

    The filter ``y[n] = x[n] - coeff * x[n-1]`` boosts higher
    frequencies, compensating for the natural spectral roll-off of
    voiced speech and improving downstream feature extraction.

    .. note::
        This is intentionally **not** part of the default
        ``preprocess()`` pipeline because pre-emphasis distorts F0
        estimation (pitch detection).  Apply it selectively before
        MFCC / spectral feature extraction only.

    Parameters
    ----------
    audio : np.ndarray
        1-D audio signal.
    coeff : float
        Pre-emphasis coefficient (default 0.97, a standard value for
        speech processing).

    Returns
    -------
    np.ndarray
        Pre-emphasised signal (same length as input).
    """
    return np.append(audio[0], audio[1:] - coeff * audio[:-1])


def preprocess(audio: np.ndarray) -> np.ndarray:
    """Run the preprocessing pipeline on a raw audio signal.

    Currently applies **peak normalisation only**, scaling the waveform
    so the loudest sample sits at ±1.0.  This makes downstream
    processing amplitude-independent without distorting the harmonic
    structure needed for accurate pitch (F0) detection.

    Parameters
    ----------
    audio : np.ndarray
        1-D float32 array of raw audio samples.

    Returns
    -------
    np.ndarray
        Normalised 1-D float32 array (same length as input).
    """
    audio = _normalize(audio)
    return audio.astype(np.float32)


# ---------------------------------------------------------------------------
# Quick smoke-test when run directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    # --- Test 1: microphone --------------------------------------------------
    print("\n=== Microphone Test ===")
    try:
        mic_audio = record_from_mic(duration=3, sr=22050)
        print(f"  Shape : {mic_audio.shape}")
        print(f"  Dtype : {mic_audio.dtype}")
        print(f"  Range : [{mic_audio.min():.4f}, {mic_audio.max():.4f}]")
    except RuntimeError as e:
        print(f"  Skipped — {e}")

    # --- Test 2: file loading ------------------------------------------------
    import sys

    if len(sys.argv) > 1:
        test_file = sys.argv[1]
        print(f"\n=== File Test: {test_file} ===")
        try:
            file_audio = load_audio_file(test_file, sr=22050)
            print(f"  Shape : {file_audio.shape}")
            print(f"  Dtype : {file_audio.dtype}")
            print(f"  Range : [{file_audio.min():.4f}, {file_audio.max():.4f}]")
        except (FileNotFoundError, ValueError, RuntimeError) as e:
            print(f"  Error — {e}")
    else:
        print("\n  (Pass an audio file path as an argument to test file loading.)")
