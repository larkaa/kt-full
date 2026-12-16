"""kNN baseline (spec): standardised spectral features (log |FFT| per axis + axis peaks), k=5."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from keytremor import keys
from keytremor import signal as ks

N_CLASSES = len(keys.CLASSES)


class KNN:
    def __init__(self, k: int = 5):
        self.k = k
        self.pipe = None

    def fit(self, x: np.ndarray, y: np.ndarray) -> "KNN":
        self.pipe = make_pipeline(StandardScaler(),
                                  KNeighborsClassifier(min(self.k, len(y)), weights="distance"))
        self.pipe.fit(ks.spectral_features(x), y)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), N_CLASSES))
        if len(x):
            out[:, self.pipe.classes_] = self.pipe.predict_proba(ks.spectral_features(x))
        return out

    def save(self, path: Path) -> None:
        Path(path).write_bytes(pickle.dumps({"k": self.k, "pipe": self.pipe}))

    @classmethod
    def load(cls, path: Path) -> "KNN":
        d = pickle.loads(Path(path).read_bytes())
        m = cls(d["k"])
        m.pipe = d["pipe"]
        return m
