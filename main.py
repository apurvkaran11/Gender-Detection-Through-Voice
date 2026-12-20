# =============================================================================
# Voice Gender Detection — Interactive CLI
# =============================================================================
#
# This script ties together all project modules into a complete,
# runnable command-line application.
#
# Modules used:
#   audio_input.py         — Task 1: mic recording & file loading
#   feature_extraction.py  — Task 2: DSP feature extraction
#   classification.py      — Task 3: rule-based & SVM classification
#
# Usage:
#   python main.py
#
# =============================================================================

from __future__ import annotations

import logging
import sys
import textwrap

import numpy as np

# --- Project modules --------------------------------------------------------
from audio_input import load_audio_file, record_from_mic
from feature_extraction import extract_features, get_feature_names
from classification import (
    DEFAULT_MODEL_PATH,
    generate_and_train_demo,
    load_svm,
    predict_gender,
)

# ---------------------------------------------------------------------------
# Display helpers
# ---------------------------------------------------------------------------

BANNER = r"""
╔══════════════════════════════════════════════════╗
║        🎙️  Voice Gender Detection System  🎙️     ║
║                  Python · DSP · ML               ║
╚══════════════════════════════════════════════════╝
"""

MENU = textwrap.dedent("""\
    ┌──────────────────────────────────────────────┐
    │  [1]  Record from laptop microphone           │
    │  [2]  Load an audio file (.wav / .mp3)        │
    │  [3]  Exit                                    │
    └──────────────────────────────────────────────┘
""")

SEPARATOR = "─" * 50


def _print_result(
    source: str,
    mean_f0: float,
    label: str,
    confidence: float,
    method: str,
) -> None:
    """Pretty-print the prediction result to the terminal."""
    conf_bar = "█" * int(confidence * 20) + "░" * (20 - int(confidence * 20))

    print(f"""
{SEPARATOR}
  📋  RESULT
{SEPARATOR}
  Source        :  {source}
  Method        :  {method.upper()}
  Mean Pitch    :  {mean_f0:.1f} Hz
  Prediction    :  {"🔵" if label == "Male" else "🔴"}  {label}
  Confidence    :  {confidence:.1%}  [{conf_bar}]
{SEPARATOR}
""")


# ---------------------------------------------------------------------------
# Core pipeline
# ---------------------------------------------------------------------------

def _run_pipeline(audio: np.ndarray, sr: int, source: str, model, method: str) -> None:
    """Execute feature extraction → classification and display results.

    Parameters
    ----------
    audio : np.ndarray
        Preprocessed 1-D audio signal.
    sr : int
        Sample rate in Hz.
    source : str
        Human-readable source description (e.g. "Microphone (3 s)").
    model
        Fitted SVM pipeline (may be ``None`` if method is ``"rule"``).
    method : str
        ``"rule"`` or ``"svm"``.
    """
    print("\n⏳ Extracting features …")
    features = extract_features(audio, sr)

    # Pull out mean F0 for the display (index 0 in feature vector).
    mean_f0 = features[0]

    print("⏳ Classifying …")
    label, confidence = predict_gender(features, model=model, method=method)

    _print_result(source, mean_f0, label, confidence, method)


# ---------------------------------------------------------------------------
# Menu actions
# ---------------------------------------------------------------------------

def _action_mic(sr: int, model, method: str) -> None:
    """Record from microphone, extract features, and predict."""
    # Prompt for recording duration.
    raw = input("  Enter recording duration in seconds [3]: ").strip()
    if raw == "":
        duration = 3.0
    else:
        try:
            duration = float(raw)
            if duration <= 0:
                raise ValueError
        except ValueError:
            print("  ⚠️  Invalid duration — using 3 seconds.\n")
            duration = 3.0

    print(f"\n🎙️  Recording {duration:.0f} seconds — speak now!\n")
    try:
        audio = record_from_mic(duration=duration, sr=sr)
    except RuntimeError as exc:
        print(f"  ❌ Microphone error: {exc}\n")
        return

    _run_pipeline(audio, sr, f"Microphone ({duration:.0f} s)", model, method)


def _action_file(sr: int, model, method: str) -> None:
    """Load an audio file, extract features, and predict."""
    file_path = input("  Enter path to audio file (.wav / .mp3): ").strip()

    if not file_path:
        print("  ⚠️  No path entered.\n")
        return

    # Strip surrounding quotes that drag-and-drop sometimes adds.
    file_path = file_path.strip("\"'")

    print(f"\n📂 Loading '{file_path}' …\n")
    try:
        audio = load_audio_file(file_path, sr=sr)
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"  ❌ Error: {exc}\n")
        return

    _run_pipeline(audio, sr, file_path, model, method)


def _choose_method(model) -> str:
    """Let the user pick rule-based or SVM classification."""
    print(textwrap.dedent("""\
        Classification method:
          [R]  Rule-based (F0 pitch threshold — no model needed)
          [S]  SVM machine-learning model
    """))
    choice = input("  Choose method [R]: ").strip().lower()
    if choice in ("s", "svm"):
        if model is None:
            print("  ⚠️  No SVM model available — falling back to rule-based.\n")
            return "rule"
        return "svm"
    return "rule"


# ---------------------------------------------------------------------------
# Model bootstrapping
# ---------------------------------------------------------------------------

def _ensure_model():
    """Load a saved SVM model, or train a demo one if none exists.

    Returns
    -------
    Pipeline or None
        Fitted SVM pipeline, or ``None`` if something went wrong.
    """
    try:
        model = load_svm(DEFAULT_MODEL_PATH)
        print(f"  ✅ SVM model loaded from {DEFAULT_MODEL_PATH.name}")
        return model
    except FileNotFoundError:
        pass

    print("  ℹ️  No saved SVM model found — training a demo model on synthetic data …")
    try:
        model = generate_and_train_demo()
        print(f"  ✅ Demo model trained and saved to {DEFAULT_MODEL_PATH.name}")
        return model
    except Exception as exc:
        print(f"  ⚠️  Could not train demo model: {exc}")
        print("      (Rule-based classification will still work.)\n")
        return None


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the interactive voice gender detection CLI."""
    # Suppress noisy library logs during interactive use.
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

    sr = 22050  # Uniform sample rate across the project.

    print(BANNER)

    # Bootstrap the SVM model once at startup.
    model = _ensure_model()
    print()

    while True:
        print(MENU)
        choice = input("  Select an option [1/2/3]: ").strip()

        if choice == "1":
            method = _choose_method(model)
            _action_mic(sr, model, method)

        elif choice == "2":
            method = _choose_method(model)
            _action_file(sr, model, method)

        elif choice == "3":
            print("\n  👋 Goodbye!\n")
            sys.exit(0)

        else:
            print("  ⚠️  Invalid choice — please enter 1, 2, or 3.\n")


if __name__ == "__main__":
    main()
