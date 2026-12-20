# =============================================================================
# Batch Dataset Trainer — Voice Gender Detection
# =============================================================================
#
# Reads all audio files (.wav, .mp3) from:
#   dataset/male/   -> Class: Male (0)
#   dataset/female/ -> Class: Female (1)
#
# Extracts all 18 DSP features and trains a calibrated SVM model.
# =============================================================================

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from audio_input import load_audio_file
from classification import DEFAULT_MODEL_PATH, train_svm
from feature_extraction import extract_features

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

SR = 22050
DATASET_DIR = Path(__file__).parent / "dataset"
ALLOWED_EXTS = {".wav", ".mp3"}


def load_folder_features(folder: Path, label_name: str) -> list[np.ndarray]:
    """Scan a directory for audio files and extract features."""
    features_list = []
    if not folder.exists():
        logger.warning("Directory does not exist: %s", folder)
        return features_list

    audio_files = [p for p in folder.iterdir() if p.suffix.lower() in ALLOWED_EXTS]
    print(f"\n📂 Scanning {label_name.upper()} folder: found {len(audio_files)} audio file(s)")

    for idx, file_path in enumerate(audio_files, start=1):
        try:
            print(f"  [{idx}/{len(audio_files)}] Processing '{file_path.name}' …", end="", flush=True)
            audio = load_audio_file(file_path, sr=SR)
            feat = extract_features(audio, sr=SR)
            features_list.append(feat)
            print(f" Done! (F0: {feat[0]:.1f} Hz)")
        except Exception as exc:
            print(f" ❌ Failed: {exc}")

    return features_list


def main() -> None:
    male_dir = DATASET_DIR / "male"
    female_dir = DATASET_DIR / "female"

    male_dir.mkdir(parents=True, exist_ok=True)
    female_dir.mkdir(parents=True, exist_ok=True)

    male_features = load_folder_features(male_dir, "Male")
    female_features = load_folder_features(female_dir, "Female")

    if len(male_features) < 2 or len(female_features) < 2:
        print("\n" + "=" * 60)
        print("⚠️  INSUFFICIENT DATASET SAMPLES")
        print("=" * 60)
        print(f"Male samples found   : {len(male_features)}")
        print(f"Female samples found : {len(female_features)}")
        print("\nPlease copy your .wav or .mp3 audio files into:")
        print(f"  Male audio   -> {male_dir}")
        print(f"  Female audio -> {female_dir}")
        print("\nThen run this script again: python train_from_folder.py\n")
        return

    # Assemble dataset
    X = np.vstack(male_features + female_features)
    y = np.array([0] * len(male_features) + [1] * len(female_features))

    print("\n" + "=" * 60)
    print("🎓 TRAINING SVM MODEL")
    print("=" * 60)
    print(f"Total samples  : {len(y)} ({len(male_features)} Male, {len(female_features)} Female)")
    print(f"Feature matrix : {X.shape}")

    pipeline = train_svm(X, y, save_path=DEFAULT_MODEL_PATH)
    train_acc = pipeline.score(X, y)

    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETED SUCCESSFULLY!")
    print(f"   Accuracy on dataset : {train_acc:.1%}")
    print(f"   Model saved to      : {DEFAULT_MODEL_PATH}")
    print("=" * 60)
    print("\nYou can now run 'python main.py' to test with your new model!\n")


if __name__ == "__main__":
    main()
