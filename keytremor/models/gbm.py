"""Spectrogram + gradient boosting: a non-neural X2 candidate.

Features per channel: log power of a short STFT (32-sample Hann, hop 16) over the window, plus
the kNN baseline's spectral features. Classifier: sklearn HistGradientBoosting, fixed settings.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy import signal as sps
from sklearn.ensemble import HistGradientBoostingClassifier

from keytremor import keys
from keytremor import signal as ks

N_CLASSES = len(keys.CLASSES)


def spectrogram_features(x: np.ndarray) -> np.ndarray:
    """(n, L, C) windows → (n, F) features."""
    x = np.asarray(x, np.float64)
    if not len(x):
        return np.zeros((0, 0))
    _, _, z = sps.stft(x, nperseg=32, noverlap=16, axis=1, boundary=None, padded=False)
    spec = np.log10(np.abs(z) ** 2 + 1e-12)  # (n, freq, C, frames)
    base = ks.spectral_features(x[:, :, :3])
    return np.concatenate([spec.reshape(len(x), -1), base], axis=1)


class GBM:
    def __init__(self, max_iter: int = 100, lr: float = 0.1, leaves: int = 15, seed: int = 0):
        self.kw = dict(max_iter=max_iter, learning_rate=lr, max_leaf_nodes=leaves,
                       early_stopping=False, l2_regularization=1.0, random_state=seed)
        self.clf = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "GBM":
        self.clf = HistGradientBoostingClassifier(**self.kw).fit(spectrogram_features(x), y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), N_CLASSES))
        if len(x):
            out[:, self.clf.classes_] = self.clf.predict_proba(spectrogram_features(x))
        return out

    def save(self, path: Path) -> None:
        Path(path).write_bytes(pickle.dumps({"kw": self.kw, "clf": self.clf}))

    @classmethod
    def load(cls, path: Path) -> "GBM":
        d = pickle.loads(Path(path).read_bytes())
        m = cls()
        m.kw, m.clf = d["kw"], d["clf"]
        return m
