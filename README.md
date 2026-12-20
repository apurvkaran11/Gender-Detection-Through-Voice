# Gender-Detection-Through-Voice
# Voice Gender Detection Using Pitch Analysis and an SVM Classifier on MFCC Features

A small, explainable voice gender detection system written in Python. Record from your microphone or load a `.wav` / `.mp3` file, and the program predicts a voice as **Male** or **Female** with a confidence value, using either a simple pitch-threshold rule or an RBF-kernel SVM.

Built as an AI/ML course project at the Department of Electronics & Telecommunication Engineering, **COEP, Pune, India**.

> The goal was not to beat published accuracy figures, but to build the whole chain once, from capturing a waveform to showing a prediction, and to understand each step well enough to explain it.

---

## Table of Contents

- [Features](#features)
- [How It Works](#how-it-works)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Dataset](#dataset)
- [Configuration](#configuration)
- [Results](#results)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [Ethical Note](#ethical-note)
- [Authors](#authors)
- [References](#references)

---

## Features

- **Two input modes:** live microphone recording (default 3 s) or audio file (`.wav`, `.mp3`)
- **Two classifiers side by side:**
  - a rule-based baseline (mean F0 threshold at 160 Hz)
  - a calibrated RBF-kernel SVM trained on 18 acoustic features
- **Explainable features:** pitch statistics, MFCCs, spectral centroid and zero-crossing rate, with no raw spectrogram pixels
- **Confidence output** for every prediction
- **Runs on an ordinary laptop**, no GPU needed
- **Readable errors:** missing file, bad extension and decode failure each print a single clear line instead of a stack trace

---

## How It Works

```
 Microphone (3 s)        Audio file (.wav / .mp3)
        \                        /
         Resample to 22,050 Hz, mono, peak normalisation
                 /                         \
   pYIN on normalised signal      Pre-emphasis (0.97)
   mean / median / std of F0      MFCC 1-13, centroid, ZCR
          (3 values)                    (15 values)
                 \                         /
                  18-element feature vector
                 /                         \
   Rule-based: mean F0 < 160 Hz     StandardScaler + RBF SVM
   -> Male, otherwise Female        (C = 1, Platt calibration)
                 \                         /
                    Label + confidence
```

### Physical motivation

Adult male vocal folds are longer and thicker, so they vibrate more slowly. Typical speaking F0 is roughly 100-146 Hz for men and 188-221 Hz for women. Men also tend to have longer vocal tracts, which lowers the formants and leaves a mark on the spectral envelope. The system measures both cues: pitch (the *source*) and spectral shape (the *filter*).

### Feature vector (18 elements)

| Index | Feature | Computed on |
|-------|---------|-------------|
| 0-2   | Mean, median, std of F0 (pYIN, voiced frames only) | Normalised signal |
| 3-15  | Mean of MFCC 1-13 | Pre-emphasised signal |
| 16    | Mean spectral centroid | Pre-emphasised signal |
| 17    | Mean zero-crossing rate | Pre-emphasised signal |

### Why pre-emphasis is only applied to part of the pipeline

Pre-emphasis, `y[n] = x[n] - 0.97 x[n-1]`, boosts high frequencies and helps spectral features. But it also boosts the harmonics relative to the fundamental, which can make pYIN lock onto the second harmonic and report **twice** the true F0. So:

- the **pitch branch** sees only the peak-normalised signal
- the **spectral branch** (MFCC, centroid, ZCR) sees the pre-emphasised signal

### Rule-based classifier

Uses only the mean F0: **Male** if below 160 Hz, otherwise **Female**. The confidence is a heuristic (not a probability):

```
c = 0.5 + 0.5 * (1 - exp(-d / 30))      d = |mean F0 - 160 Hz|
```

| Distance from 160 Hz | Confidence |
|----------------------|-----------|
| 0 Hz  | 0.50 |
| 30 Hz | 0.82 |
| 40 Hz | 0.87 |
| 60 Hz | 0.93 |

If no voiced frames are found, it falls back to "Male" with confidence 0.5 (an arbitrary fallback, see [Limitations](#limitations)).

### SVM classifier

A scikit-learn pipeline: `StandardScaler` -> `SVC(kernel="rbf", C=1, gamma="scale")` wrapped in `CalibratedClassifierCV` (sigmoid / Platt scaling, 5-fold, `ensemble=False`). The confidence shown is the probability of the predicted class. Hyperparameters were deliberately **not tuned**, since a grid search on a few dozen samples would mostly fit noise.

---

## Project Structure

```
.
├── audio_input.py          # Recording, file loading, normalisation
├── feature_extraction.py   # 18-element feature vector + feature names
├── classification.py       # Rule + SVM classifiers, pipeline builder,
│                           # model save/load, predict_gender() entry point
├── main.py                 # Interactive command-line program
├── train_model.py          # Record or load samples by hand, then train
├── train_from_folder.py    # Train from dataset/male and dataset/female
├── download_and_train.py   # Fetch public clips, train, evaluate, save
├── gender_svm_model.pkl    # Saved trained pipeline (joblib)
└── test_tone.wav           # 1 s mono 22,050 Hz clip for loader testing
```

---

## Installation

**Requirements:** Python 3 and a working microphone (only for live recording).

```bash
git clone <your-repo-url>
cd <your-repo-folder>
pip install numpy librosa sounddevice soundfile scikit-learn joblib
```

> **Pin your scikit-learn version.** Pickled models are tied to the scikit-learn version that wrote them. The shipped `gender_svm_model.pkl` was written with scikit-learn **1.9.1**; loading it under 1.8.0 raises an `InconsistentVersionWarning`. Add a `requirements.txt` with pinned versions, or retrain locally with `download_and_train.py`.

---

## Usage

### 1. Train (or reproduce the experiment)

```bash
python download_and_train.py
```

This downloads the clips, extracts features, trains, evaluates on a held-out split and saves the model. Downloads that fail are skipped silently, so **check the final clip count** after a run.

### 2. Run the interactive program

```bash
python main.py
```

Menu: record from microphone, load a file, or exit. Before each prediction you choose the **rule-based** or **SVM** method. If no saved model exists, the program trains a demonstration model on synthetic data so that it still runs.

> ⚠️ The synthetic fallback should **not** be trusted. Its assumed centroid (1.4-1.9 kHz) and ZCR (0.05-0.08) are far from what real, pre-emphasised recordings produce (about 3.3 kHz and 0.26), so real recordings would look like outliers.

Example result screen:

```
RESULT
Source     : [file or microphone]
Method     : SVM
Mean Pitch : [xxx.x] Hz
Prediction : [Male / Female]
Confidence : [xx.x%] [bar of 20 blocks]
```

### 3. Train on your own recordings

Place `.wav` / `.mp3` files in:

```
dataset/male/
dataset/female/
```

then run:

```bash
python train_from_folder.py
```

> This script reports accuracy on the **training data only**. Do not quote it as a performance figure.

`train_model.py` offers the same through an interactive prompt with live recording.

### 4. Module smoke tests

Each module can be run on its own:

```bash
python audio_input.py          # records 3 s, prints shape / dtype / amplitude range
python feature_extraction.py   # prints all 18 named features (440 Hz tone if no file given)
python classification.py       # trains demo SVM, predicts, saves, reloads, checks round trip
```

These confirm the code runs and shapes/types are right. They say nothing about accuracy.

---

## Dataset

52 short clips from 12 speakers (26 male clips, 26 female clips), from two public corpora:

| Source | Speakers | Gender | Clips |
|--------|----------|--------|-------|
| CMU Arctic (slt, clb) | 2 | Female | 20 |
| LibriSpeech (16, 19, 22) | 3 | Female | 6 |
| CMU Arctic (bdl, rms) | 2 | Male | 12 |
| CMU Arctic (jmk, ksp) | 2 | Male | 8 |
| LibriSpeech (17, 26, 27) | 3 | Male | 6 |
| **Total** | **12** (5 F / 7 M) | | **52** |

- **CMU Arctic**: studio recordings of single speakers reading fixed sentences
- **LibriSpeech**: derived from audio books; clips taken from [x4nth055/gender-recognition-by-voice](https://github.com/x4nth055/gender-recognition-by-voice)
- Labels: `0` = male, `1` = female
- Split: 80/20, stratified, seed 42 -> 41 train / 11 test clips. The final saved model is refit on all 52 clips, so it has no held-out score of its own.

---

## Configuration

| Setting | Value |
|---------|-------|
| Sampling rate | 22,050 Hz, mono, float32 |
| Default recording length | 3 s |
| Analysis window / hop | 2048 / 512 samples (~93 ms / ~23 ms) |
| F0 search range | 65-300 Hz |
| Pre-emphasis coefficient | 0.97 |
| Number of MFCCs | 13 |
| Rule threshold | 160 Hz |
| SVM kernel, C, gamma | RBF, 1.0, `scale` |
| Calibration | Sigmoid, 5-fold |
| Train/test split | 80/20, stratified, seed 42 |

---

## Results

Both classifiers were evaluated on the same 11 held-out clips. The rule uses only the F0 feature; the SVM uses the full vector.

| Measure | Rule-based | SVM | Support |
|---------|-----------|-----|---------|
| Accuracy | TODO | TODO | 11 |
| Male recall | TODO | TODO | TODO |
| Female recall | TODO | TODO | TODO |
| Male F1 | - | TODO | TODO |
| Female F1 | - | TODO | TODO |

> 📝 **Fill in the `TODO` cells** with the numbers from your `download_and_train.py` run. The source report left these as placeholders.

Dataset and model statistics reported in the study:

- Pooled mean F0 of the 52 clips: **150.3 Hz** (std 46.6 Hz)
- The SVM kept **35 of 52** clips as support vectors (19 male, 16 female), about two thirds of the data

Feature statistics stored in the fitted scaler:

| Feature | Mean | Std. dev. |
|---------|------|-----------|
| Mean F0 (Hz) | 150.3 | 46.6 |
| Median F0 (Hz) | 149.0 | 47.1 |
| Std of F0 (Hz) | 20.7 | 10.2 |
| MFCC 1 | -351.4 | 34.7 |
| MFCC 2 | 49.8 | 20.0 |
| Spectral centroid (Hz) | 3322 | 279.7 |
| Zero-crossing rate | 0.256 | 0.040 |

### How to read these numbers

- **Tiny test set.** With 11 clips, one error shifts accuracy by 9.1 percentage points. Even a perfect 11/11 only supports a ~72% lower bound at 95% confidence. Differences of one or two clips between the rule and the SVM are not evidence that one method is better.
- **Speaker leakage.** The split is by *clip*, not by *speaker*, so a test clip usually has a training clip from the same person, room and microphone. The SVM can exploit this by memorising per-speaker MFCC patterns. The rule-based method has no training step and is unaffected. Any SVM advantage on this split may be partly speaker memorisation.
- A fair test would hold out whole speakers, e.g. with scikit-learn's `GroupKFold`.

---

## Limitations

- **Data:** 52 clips from 12 speakers is enough to show the pipeline works, not to measure how well it works.
- **Recording conditions:** Training audio is clean, studio or audio-book English. No noise or microphone-mismatch experiments were run, so live laptop-mic accuracy is unknown. No non-English speech was tested.
- **Silence and averaging:** F0 statistics use voiced frames only, but MFCC, centroid and ZCR averages run over *all* frames, so leading and trailing silence changes them. Peak normalisation depends on a single sample, so one click or pop can scale down the whole clip.
- **Pitch range:** The F0 search stops at 300 Hz. This is fine for adults but not for children, whose pitch would be clipped or misreported, and the rule would call them female.
- **Failure cases:** A silent or fully unvoiced recording is labelled **Male** (confidence 0.5) by the rule, and the SVM receives three zeros in the F0 slots, which it never saw in training. Both should return "unable to decide".
- **Model portability:** The pickled model is tied to the scikit-learn version that wrote it.

---

## Future Work

1. Speaker-independent evaluation on a larger corpus with self-reported gender labels (e.g. Mozilla Common Voice)
2. Return "unable to decide" for silent input and low-confidence predictions (e.g. confidence below 0.6)
3. Trim silence / add voice-activity detection before the spectral branch
4. Add formant estimates and delta-MFCCs
5. Tune `C` and `gamma` with grouped cross-validation
6. Test with added background noise and different microphones
7. Compare against a small neural network on log-mel spectrograms

---

## Ethical Note

This system predicts a **binary label from acoustic properties of a voice**. It does not know a person's gender. Many people's voices do not match the typical range for their gender, and the system has no category for them. Treat results as a statistical guess about vocal characteristics, and **do not use this program to make decisions about individuals.**

---

## Authors

**Group 7**, Department of Electronics & Telecommunication Engineering, COEP, Pune, India

- Apurv Karan


**Guide:** Dr. Nilima Kolhare

---

## References

1. B. McFee et al., "librosa: Audio and music signal analysis in Python," *Proc. 14th Python in Science Conf.*, 2015.
2. M. Mauch and S. Dixon, "pYIN: A fundamental frequency estimator using probabilistic threshold distributions," *Proc. IEEE ICASSP*, 2014.
3. A. de Cheveigné and H. Kawahara, "YIN, a fundamental frequency estimator for speech and music," *J. Acoust. Soc. Am.*, vol. 111, no. 4, 2002.
4. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," *JMLR*, vol. 12, 2011.
5. C. Cortes and V. Vapnik, "Support-vector networks," *Machine Learning*, vol. 20, no. 3, 1995.
6. J. Kominek and A. W. Black, "The CMU Arctic speech databases," *Proc. 5th ISCA Speech Synthesis Workshop*, 2004.
7. V. Panayotov et al., "Librispeech: An ASR corpus based on public domain audio books," *Proc. IEEE ICASSP*, 2015.
8. J. C. Platt, "Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods," *Advances in Large Margin Classifiers*, MIT Press, 1999.
9. S. B. Davis and P. Mermelstein, "Comparison of parametric representations for monosyllabic word recognition in continuously spoken sentences," *IEEE Trans. ASSP*, vol. 28, no. 4, 1980.
10. I. R. Titze, *Principles of Voice Production*, Prentice Hall, 1994.
11. L. R. Rabiner and R. W. Schafer, *Theory and Applications of Digital Speech Processing*, Pearson, 2010.
12. x4nth055, "gender-recognition-by-voice," GitHub repository. https://github.com/x4nth055/gender-recognition-by-voice

---

## License

_Add a license of your choice (e.g. MIT) before publishing._
