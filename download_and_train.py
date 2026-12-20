# =============================================================================
# Automated Dataset Downloader & Model Trainer
# Voice Gender Detection Project
# =============================================================================
#
# Downloads authentic male & female speech audio files from:
#   1. CMU Arctic Speech Database (multiple speakers, accents)
#   2. LibriSpeech Speech Corpus (verified male/female audio clips)
#
# Automatically extracts DSP features, trains the SVM classifier,
# evaluates test accuracy, and saves 'gender_svm_model.pkl'.
# =============================================================================

from __future__ import annotations

import logging
from pathlib import Path
import urllib.request
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from audio_input import load_audio_file
from feature_extraction import extract_features
from classification import DEFAULT_MODEL_PATH, train_svm

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

SR = 22050
DATASET_DIR = Path(__file__).parent / "dataset"
MALE_DIR = DATASET_DIR / "male"
FEMALE_DIR = DATASET_DIR / "female"

# ---------------------------------------------------------------------------
# Audio Source URLs
# ---------------------------------------------------------------------------

CMU_BASE = "http://www.festvox.org/cmu_arctic/cmu_arctic"
LIBRI_BASE = "https://raw.githubusercontent.com/x4nth055/gender-recognition-by-voice/master/test-samples"

AUDIO_SOURCES: dict[str, list[tuple[str, str]]] = {
    "female": [
        # CMU Arctic speaker 'slt' (US Female)
        *[(f"cmu_slt_{i:04d}.wav", f"{CMU_BASE}/cmu_us_slt_arctic/wav/arctic_a{i:04d}.wav") for i in range(1, 11)],
        # CMU Arctic speaker 'clb' (US Female 2)
        *[(f"cmu_clb_{i:04d}.wav", f"{CMU_BASE}/cmu_us_clb_arctic/wav/arctic_a{i:04d}.wav") for i in range(1, 11)],
        # LibriSpeech verified female speakers (IDs 16, 19, 22)
        ("libri_f_16_0002.wav", f"{LIBRI_BASE}/16-122828-0002.wav"),
        ("libri_f_16_0007.wav", f"{LIBRI_BASE}/16-122828-0007.wav"),
        ("libri_f_19_0005.wav", f"{LIBRI_BASE}/19-227-0005.wav"),
        ("libri_f_19_0031.wav", f"{LIBRI_BASE}/19-227-0031.wav"),
        ("libri_f_22_0001.wav", f"{LIBRI_BASE}/22-121148-0001.wav"),
        ("libri_f_22_0003.wav", f"{LIBRI_BASE}/22-121148-0003.wav"),
    ],
    "male": [
        # CMU Arctic speaker 'bdl' (US Male 1)
        *[(f"cmu_bdl_{i:04d}.wav", f"{CMU_BASE}/cmu_us_bdl_arctic/wav/arctic_a{i:04d}.wav") for i in range(1, 7)],
        # CMU Arctic speaker 'rms' (US Male 2)
        *[(f"cmu_rms_{i:04d}.wav", f"{CMU_BASE}/cmu_us_rms_arctic/wav/arctic_a{i:04d}.wav") for i in range(1, 7)],
        # CMU Arctic speaker 'jmk' (Canadian Male)
        *[(f"cmu_jmk_{i:04d}.wav", f"{CMU_BASE}/cmu_us_jmk_arctic/wav/arctic_a{i:04d}.wav") for i in range(1, 5)],
        # CMU Arctic speaker 'ksp' (Indian Male)
        *[(f"cmu_ksp_{i:04d}.wav", f"{CMU_BASE}/cmu_us_ksp_arctic/wav/arctic_a{i:04d}.wav") for i in range(1, 5)],
        # LibriSpeech verified male speakers (IDs 17, 26, 27)
        ("libri_m_17_0002.wav", f"{LIBRI_BASE}/17-363-0002.wav"),
        ("libri_m_17_0003.wav", f"{LIBRI_BASE}/17-363-0003.wav"),
        ("libri_m_26_0004.wav", f"{LIBRI_BASE}/26-496-0004.wav"),
        ("libri_m_26_0005.wav", f"{LIBRI_BASE}/26-496-0005.wav"),
        ("libri_m_27_0002.wav", f"{LIBRI_BASE}/27-124992-0002.wav"),
        ("libri_m_27_0003.wav", f"{LIBRI_BASE}/27-124992-0003.wav"),
    ]
}


def download_audio_files() -> None:
    """Download audio clips into dataset/male and dataset/female."""
    MALE_DIR.mkdir(parents=True, exist_ok=True)
    FEMALE_DIR.mkdir(parents=True, exist_ok=True)

    headers = {"User-Agent": "VoiceGenderDetection/1.0"}

    for gender, files in AUDIO_SOURCES.items():
        target_dir = FEMALE_DIR if gender == "female" else MALE_DIR
        print(f"\n📥 Downloading {len(files)} {gender.upper()} voice samples into '{target_dir.name}/' ...")

        for idx, (filename, url) in enumerate(files, start=1):
            dest = target_dir / filename
            if dest.exists() and dest.stat().st_size > 1000:
                print(f"  [{idx:02d}/{len(files)}] {filename} (already downloaded)")
                continue

            try:
                req = urllib.request.Request(url, headers=headers)
                with urllib.request.urlopen(req, timeout=15) as resp, open(dest, "wb") as f:
                    f.write(resp.read())
                print(f"  [{idx:02d}/{len(files)}] {filename} ({dest.stat().st_size // 1024} KB)")
            except Exception as e:
                print(f"  [{idx:02d}/{len(files)}] ❌ Failed {filename}: {e}")


def extract_features_from_dir(folder: Path, label_name: str) -> tuple[np.ndarray, list[float]]:
    """Extract 18 DSP features for every audio file in a folder."""
    files = sorted([p for p in folder.iterdir() if p.suffix.lower() in {".wav", ".mp3"}])
    features = []
    pitches = []

    print(f"\n⚙️  Processing {len(files)} {label_name.upper()} audio files ...")
    for idx, path in enumerate(files, start=1):
        try:
            audio = load_audio_file(path, sr=SR)
            feat = extract_features(audio, sr=SR)
            features.append(feat)
            pitches.append(feat[0])
            print(f"  [{idx:02d}/{len(files)}] {path.name:<24} Pitch F0: {feat[0]:5.1f} Hz")
        except Exception as e:
            print(f"  [{idx:02d}/{len(files)}] ❌ Error on {path.name}: {e}")

    return np.array(features), pitches


def main() -> None:
    print("=" * 65)
    print("      🎙️  AUTOMATED DATASET DOWNLOAD & SVM TRAINING  🎙️")
    print("=" * 65)

    # 1. Download
    download_audio_files()

    # 2. Extract features
    X_female, female_pitches = extract_features_from_dir(FEMALE_DIR, "Female")
    X_male, male_pitches = extract_features_from_dir(MALE_DIR, "Male")

    if len(X_female) == 0 or len(X_male) == 0:
        print("❌ Dataset download or feature extraction failed.")
        return

    # Print pitch summary
    print("\n" + "=" * 65)
    print("📊 ACOUSTIC PITCH (F0) DISTRIBUTION IN REAL DATASET:")
    print("=" * 65)
    print(f"  Male Voices   : Mean F0 = {np.mean(male_pitches):5.1f} Hz  (Range: {np.min(male_pitches):.1f} - {np.max(male_pitches):.1f} Hz)")
    print(f"  Female Voices : Mean F0 = {np.mean(female_pitches):5.1f} Hz  (Range: {np.min(female_pitches):.1f} - {np.max(female_pitches):.1f} Hz)")

    # 3. Assemble Dataset
    X = np.vstack([X_male, X_female])
    y = np.array([0] * len(X_male) + [1] * len(X_female))  # 0: Male, 1: Female

    # Train / Test split (80% train, 20% test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print("\n" + "=" * 65)
    print(f"🎓 TRAINING SVM MODEL ON {len(X_train)} SAMPLES (Testing on {len(X_test)} samples) ...")
    print("=" * 65)

    pipeline = train_svm(X_train, y_train, save_path=DEFAULT_MODEL_PATH)

    # Evaluate on held-out test set
    y_pred = pipeline.predict(X_test)
    test_acc = accuracy_score(y_test, y_pred)

    print("\n" + "=" * 65)
    print(f"🎯 TEST SET ACCURACY : {test_acc * 100:.1f}%")
    print("=" * 65)
    print("\nDetailed Evaluation Report:")
    print(classification_report(y_test, y_pred, target_names=["Male", "Female"]))

    # Retrain on the full dataset so the saved model has maximum data
    print("💾 Finalizing and saving production model on all 52 samples ...")
    train_svm(X, y, save_path=DEFAULT_MODEL_PATH)

    print(f"✅ Production model saved to: {DEFAULT_MODEL_PATH.name}")
    print("\nYou can now test live with: python main.py")


if __name__ == "__main__":
    main()
