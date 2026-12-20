# =============================================================================
# SVM Training Script — Record Real Voice Samples & Train
# Voice Gender Detection Project
# =============================================================================
#
# Usage:
#   python train_model.py
#
# This script walks you through:
#   1. Recording male voice samples (yours + friends/family)
#   2. Recording female voice samples
#   3. Extracting features from each sample
#   4. Training the SVM and saving the model
#
# You can also load .wav/.mp3 files instead of recording live.
# =============================================================================

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np

from audio_input import load_audio_file, record_from_mic
from feature_extraction import extract_features
from classification import train_svm, DEFAULT_MODEL_PATH

logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")

SR = 22050
DURATION = 4  # seconds per sample


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _collect_sample_mic(label: str, index: int) -> np.ndarray | None:
    """Record one voice sample from the microphone."""
    input(f"\n  🎙️  [{label} sample #{index}] Press ENTER then speak for {DURATION}s … ")
    try:
        audio = record_from_mic(duration=DURATION, sr=SR)
        features = extract_features(audio, sr=SR)
        print(f"     ✅ Captured — Mean F0: {features[0]:.1f} Hz")
        return features
    except Exception as e:
        print(f"     ❌ Error: {e}")
        return None


def _collect_sample_file(label: str, index: int) -> np.ndarray | None:
    """Load one voice sample from a file."""
    path = input(f"  📂 [{label} sample #{index}] Enter file path: ").strip().strip("\"'")
    if not path:
        print("     ⚠️  Skipped (empty path).")
        return None
    try:
        audio = load_audio_file(path, sr=SR)
        features = extract_features(audio, sr=SR)
        print(f"     ✅ Loaded — Mean F0: {features[0]:.1f} Hz")
        return features
    except Exception as e:
        print(f"     ❌ Error: {e}")
        return None


def _collect_samples(label: str, class_id: int) -> list[np.ndarray]:
    """Collect multiple samples for one gender class."""
    print(f"\n{'═' * 50}")
    print(f"  Collecting {label.upper()} voice samples")
    print(f"  (Minimum 3 recommended, more = better accuracy)")
    print(f"{'═' * 50}")

    samples = []

    while True:
        print(f"\n  Samples collected so far: {len(samples)}")
        print("  [1] Record from microphone")
        print("  [2] Load from audio file")
        print("  [3] Done collecting this class")

        choice = input("  Choice [1/2/3]: ").strip()

        if choice == "1":
            feat = _collect_sample_mic(label, len(samples) + 1)
            if feat is not None:
                samples.append(feat)

        elif choice == "2":
            feat = _collect_sample_file(label, len(samples) + 1)
            if feat is not None:
                samples.append(feat)

        elif choice == "3":
            if len(samples) < 2:
                print(f"  ⚠️  You need at least 2 {label} samples. Please add more.")
                continue
            break

        else:
            print("  ⚠️  Invalid choice.")

    return samples


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("""
╔══════════════════════════════════════════════════╗
║       🎓  Voice Gender — SVM Training Tool  🎓   ║
╚══════════════════════════════════════════════════╝

  This tool will help you train the SVM classifier
  using real voice recordings.

  📌 Tips for best results:
     • Record at least 5 samples per gender
     • Use different speakers if possible
     • Speak naturally (a full sentence works best)
     • Keep background noise low
""")

    # --- Collect male samples (class 0) ------------------------------------
    male_samples = _collect_samples("Male", 0)

    # --- Collect female samples (class 1) ----------------------------------
    female_samples = _collect_samples("Female", 1)

    # --- Build training matrix ---------------------------------------------
    X = np.vstack(male_samples + female_samples)
    y = np.array(
        [0] * len(male_samples) + [1] * len(female_samples)
    )

    print(f"\n{'═' * 50}")
    print(f"  Training dataset:")
    print(f"    Male samples   : {len(male_samples)}")
    print(f"    Female samples : {len(female_samples)}")
    print(f"    Feature matrix : {X.shape}")
    print(f"{'═' * 50}")

    # --- Train -------------------------------------------------------------
    print("\n⏳ Training SVM …\n")
    model = train_svm(X, y, save_path=DEFAULT_MODEL_PATH)

    accuracy = model.score(X, y)
    print(f"\n  ✅ Training complete!")
    print(f"     Training accuracy : {accuracy:.1%}")
    print(f"     Model saved to    : {DEFAULT_MODEL_PATH.name}")
    print(f"\n  You can now run 'python main.py' and use the SVM method.")
    print(f"  The model will be loaded automatically.\n")


if __name__ == "__main__":
    main()
