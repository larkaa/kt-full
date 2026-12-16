"""Per-key classifiers. Each model has fit(x, y), predict_proba(x) -> (n, 31), save(path), load(path).

x is (n, L, C) high-passed windows from keytremor.features (C = 3 accel axes, 6 with gyro, ×3
with sequence context); y holds class indices (keys.CLASSES).
- knn: spec baseline (spectral features, k=5)
- cnn: PyTorch nets (models/nets.py); arch= cnn | rescnn | inception | ctx
- gbm: STFT log-power + gradient boosting
"""

from __future__ import annotations

from keytremor.models import cnn, gbm, knn

MODELS = {"knn": knn.KNN, "cnn": cnn.CNN, "gbm": gbm.GBM}


def make(name: str, **kw):
    return MODELS[name](**kw)


def load(name: str, path):
    return MODELS[name].load(path)
