# =============================================================================
# Classification Engine Module
# Voice Gender Detection Project
# =============================================================================
#
# Dependencies (already installed with previous tasks):
#   pip install numpy scikit-learn joblib
#
# This module provides two classification approaches:
#   A) Rule-based threshold on mean fundamental frequency (F0).
#   B) SVM classifier trained on the 18-element feature vector from Task 2.
# =============================================================================

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Index of mean F0 inside the 18-element feature vector (see Task 2).
_MEAN_F0_INDEX: int = 0

# Default F0 threshold (Hz) for the rule-based classifier.
# Values below this → Male; at or above → Female.
F0_THRESHOLD_HZ: float = 160.0

# Default path for persisting the trained SVM model.
DEFAULT_MODEL_PATH: Path = Path(__file__).with_name("gender_svm_model.pkl")

# Human-readable label map.
LABELS: dict[int, str] = {0: "Male", 1: "Female"}


# ---------------------------------------------------------------------------
# Approach A — Rule-Based (F0 Threshold)
# ---------------------------------------------------------------------------

def _predict_rule_based(
    features: np.ndarray,
    threshold: float = F0_THRESHOLD_HZ,
) -> Tuple[str, float]:
    """Classify gender using a simple F0 threshold.

    Decision rule
    -------------
    * mean F0  <  threshold  →  **Male**
    * mean F0  ≥  threshold  →  **Female**

    A rudimentary confidence score is derived from how far the F0 sits
    from the threshold, capped at [0.5, 1.0].  A prediction right at
    the boundary yields 0.5 (coin-flip); one far from it approaches 1.0.

    Parameters
    ----------
    features : np.ndarray
        The 18-element feature vector from ``extract_features()``.
    threshold : float
        F0 decision boundary in Hz (default 160 Hz).

    Returns
    -------
    tuple of (label, confidence)
        ``label`` is ``"Male"`` or ``"Female"``.
        ``confidence`` is a float in ``[0.5, 1.0]``.
    """
    mean_f0 = features[_MEAN_F0_INDEX]

    if mean_f0 == 0.0:
        logger.warning(
            "Mean F0 is 0 — no voiced speech detected. "
            "Defaulting to 'Male' with low confidence."
        )
        return "Male", 0.5

    label = "Male" if mean_f0 < threshold else "Female"

    # Confidence: logistic-style scaling of distance from threshold.
    # |distance| of ~40 Hz → confidence ≈ 0.95.
    distance = abs(mean_f0 - threshold)
    confidence = 0.5 + 0.5 * (1 - np.exp(-distance / 30.0))

    logger.info(
        "Rule-based → %s  (F0=%.1f Hz, threshold=%.1f Hz, conf=%.2f)",
        label, mean_f0, threshold, confidence,
    )
    return label, float(confidence)


# ---------------------------------------------------------------------------
# Approach B — SVM Classifier
# ---------------------------------------------------------------------------

def build_svm_pipeline() -> Pipeline:
    """Create an untrained SVM pipeline with feature scaling.

    The pipeline applies ``StandardScaler`` (zero mean, unit variance)
    before a radial-basis-function SVM.  ``probability=True`` enables
    ``predict_proba`` for confidence scores.

    Returns
    -------
    sklearn.pipeline.Pipeline
        An unfitted ``StandardScaler → SVC`` pipeline.
    """
    return Pipeline([
        ("scaler", StandardScaler()),
        ("svm", CalibratedClassifierCV(
            estimator=SVC(kernel="rbf", C=1.0, gamma="scale", random_state=42),
            ensemble=False,
        )),
    ])


def train_svm(
    X: np.ndarray,
    y: np.ndarray,
    save_path: Path | str | None = DEFAULT_MODEL_PATH,
) -> Pipeline:
    """Train (or retrain) the SVM pipeline and optionally save it.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape ``(n_samples, 18)``.
    y : np.ndarray
        Labels array of shape ``(n_samples,)`` with values
        ``0`` (Male) or ``1`` (Female).
    save_path : Path, str, or None
        If not ``None``, the fitted model is persisted to this path
        via ``joblib``.

    Returns
    -------
    Pipeline
        The fitted pipeline.
    """
    pipeline = build_svm_pipeline()
    logger.info("Training SVM on %d samples …", len(y))
    pipeline.fit(X, y)

    train_accuracy = pipeline.score(X, y)
    logger.info("Training accuracy: %.2f%%", train_accuracy * 100)

    if save_path is not None:
        save_path = Path(save_path)
        joblib.dump(pipeline, save_path)
        logger.info("Model saved to '%s'.", save_path)

    return pipeline


def generate_synthetic_dataset(
    n_samples: int = 400,
    random_state: int = 42,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate a synthetic training dataset for demonstration purposes.

    Creates plausible feature vectors that mimic the statistical
    distribution of male and female voices, so the SVM can be tested
    end-to-end without requiring a real labelled dataset.

    The synthetic data follows approximate population statistics:

    ========  ======  ========  =========
    Feature   Male μ  Female μ  Unit
    ========  ======  ========  =========
    Mean F0     120      210    Hz
    Median F0   118      208    Hz
    Std F0       15       20    Hz
    MFCCs     varies  varies   (unitless)
    Centroid    1400     1900   Hz
    ZCR        0.05     0.08   (ratio)
    ========  ======  ========  =========

    Parameters
    ----------
    n_samples : int
        Total number of samples (split evenly between classes).
    random_state : int
        Seed for reproducibility.

    Returns
    -------
    tuple of (X, y)
        ``X`` has shape ``(n_samples, 18)``; ``y`` has shape
        ``(n_samples,)`` with values ``0`` / ``1``.
    """
    rng = np.random.default_rng(random_state)
    half = n_samples // 2

    def _make_class(mean_f0, median_f0, std_f0, centroid, zcr, n):
        """Build n synthetic feature rows for one gender class."""
        f0_mean = rng.normal(mean_f0, 15, n)
        f0_median = rng.normal(median_f0, 15, n)
        f0_std = np.abs(rng.normal(std_f0, 5, n))
        mfccs = rng.normal(0, 25, (n, 13))
        # Shift MFCC-1 to differ between genders (lower for male).
        mfccs[:, 0] += mean_f0 * (-3.0)
        centroids = rng.normal(centroid, 200, n)
        zcrs = np.abs(rng.normal(zcr, 0.02, n))
        return np.column_stack([
            f0_mean, f0_median, f0_std, mfccs, centroids, zcrs,
        ])

    X_male = _make_class(120, 118, 15, 1400, 0.05, half)
    X_female = _make_class(210, 208, 20, 1900, 0.08, n_samples - half)

    X = np.vstack([X_male, X_female])
    y = np.array([0] * half + [1] * (n_samples - half))

    # Shuffle together.
    perm = rng.permutation(n_samples)
    return X[perm], y[perm]


def load_svm(model_path: Path | str = DEFAULT_MODEL_PATH) -> Pipeline:
    """Load a previously saved SVM pipeline from disk.

    Parameters
    ----------
    model_path : Path or str
        Path to a ``joblib``-serialised model file.

    Returns
    -------
    Pipeline
        The fitted pipeline.

    Raises
    ------
    FileNotFoundError
        If the model file does not exist.
    """
    model_path = Path(model_path)
    if not model_path.exists():
        raise FileNotFoundError(
            f"No saved model found at '{model_path}'. "
            "Train one first with train_svm() or generate_and_train_demo()."
        )
    pipeline = joblib.load(model_path)
    logger.info("Model loaded from '%s'.", model_path)
    return pipeline


def _predict_svm(
    features: np.ndarray,
    model: Pipeline,
) -> Tuple[str, float]:
    """Classify gender using a trained SVM pipeline.

    Parameters
    ----------
    features : np.ndarray
        The 18-element feature vector.
    model : Pipeline
        A fitted ``StandardScaler → SVC`` pipeline.

    Returns
    -------
    tuple of (label, confidence)
        ``label`` is ``"Male"`` or ``"Female"``.
        ``confidence`` is the SVM's predicted probability for the
        chosen class, in ``[0.0, 1.0]``.
    """
    X = features.reshape(1, -1)
    pred = int(model.predict(X)[0])
    proba = model.predict_proba(X)[0]  # [P(Male), P(Female)]
    confidence = float(proba[pred])
    label = LABELS[pred]

    logger.info("SVM → %s  (confidence=%.2f)", label, confidence)
    return label, confidence


# ---------------------------------------------------------------------------
# 3. Unified Prediction API
# ---------------------------------------------------------------------------

def predict_gender(
    features: np.ndarray,
    model: Pipeline | None = None,
    method: Literal["rule", "svm"] = "rule",
) -> Tuple[str, float]:
    """Predict gender from a feature vector.

    This is the single entry-point that downstream code (CLI, dashboard,
    API) should call.

    Parameters
    ----------
    features : np.ndarray
        The 18-element feature vector produced by
        ``feature_extraction.extract_features()``.
    model : Pipeline or None
        A fitted SVM pipeline.  Required when ``method="svm"``;
        ignored when ``method="rule"``.
    method : ``"rule"`` or ``"svm"``
        Which classification approach to use.

    Returns
    -------
    tuple of (label, confidence)
        ``label``  — ``"Male"`` or ``"Female"``.
        ``confidence`` — a float indicating prediction certainty
        (higher is more confident).

    Raises
    ------
    ValueError
        If the feature vector has the wrong shape or an unknown method
        is specified.
    RuntimeError
        If ``method="svm"`` but no fitted model is provided.

    Examples
    --------
    >>> # Rule-based
    >>> predict_gender(features, method="rule")
    ('Male', 0.87)

    >>> # SVM-based
    >>> model = load_svm("gender_svm_model.pkl")
    >>> predict_gender(features, model=model, method="svm")
    ('Female', 0.94)
    """
    # --- input validation ---------------------------------------------------
    if features.ndim != 1 or features.shape[0] != 18:
        raise ValueError(
            f"Expected a 1-D feature vector of length 18, "
            f"got shape {features.shape}."
        )

    # --- dispatch -----------------------------------------------------------
    if method == "rule":
        return _predict_rule_based(features)

    if method == "svm":
        if model is None:
            raise RuntimeError(
                "An SVM model must be provided when method='svm'. "
                "Pass a fitted pipeline via the 'model' argument, or "
                "use load_svm() to load one from disk."
            )
        return _predict_svm(features, model)

    raise ValueError(f"Unknown method '{method}'. Use 'rule' or 'svm'.")


# ---------------------------------------------------------------------------
# Convenience: generate data + train in one call
# ---------------------------------------------------------------------------

def generate_and_train_demo(
    n_samples: int = 400,
    save_path: Path | str | None = DEFAULT_MODEL_PATH,
) -> Pipeline:
    """Generate synthetic data and train an SVM — one-liner for quick demos.

    Parameters
    ----------
    n_samples : int
        Total synthetic samples (evenly split between classes).
    save_path : Path, str, or None
        Where to save the fitted model (``None`` to skip saving).

    Returns
    -------
    Pipeline
        The fitted SVM pipeline.
    """
    X, y = generate_synthetic_dataset(n_samples=n_samples)
    return train_svm(X, y, save_path=save_path)


# ---------------------------------------------------------------------------
# Quick smoke-test when run directly
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    import sys

    # --- build or load a demo model ----------------------------------------
    print("=== Training demo SVM on synthetic data ===")
    svm_model = generate_and_train_demo(n_samples=400)

    # --- obtain a real feature vector, or fake one --------------------------
    if len(sys.argv) > 1:
        from audio_input import load_audio_file
        from feature_extraction import extract_features

        audio = load_audio_file(sys.argv[1], sr=22050)
        features = extract_features(audio, sr=22050)
    else:
        print("\nNo audio file provided — using a synthetic feature vector.\n")
        # Simulate a male voice: low F0, typical MFCCs, low centroid/ZCR.
        features = np.array([
            125.0, 123.0, 12.0,                          # F0 stats
            -400, 30, 20, 10, -5, -15, -25, -30, -35,    # MFCCs 1-9
            -28, -18, -7, 4,                              # MFCCs 10-13
            1350.0, 0.045,                                # centroid, ZCR
        ])

    # --- predict with both methods -----------------------------------------
    print("=== Rule-Based Prediction ===")
    label_r, conf_r = predict_gender(features, method="rule")
    print(f"  Result : {label_r}  (confidence: {conf_r:.2f})\n")

    print("=== SVM Prediction ===")
    label_s, conf_s = predict_gender(features, model=svm_model, method="svm")
    print(f"  Result : {label_s}  (confidence: {conf_s:.2f})\n")

    # --- also test model persistence ----------------------------------------
    print("=== Model Save / Load Round-Trip ===")
    loaded_model = load_svm(DEFAULT_MODEL_PATH)
    label_l, conf_l = predict_gender(features, model=loaded_model, method="svm")
    print(f"  Result : {label_l}  (confidence: {conf_l:.2f})")
