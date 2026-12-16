"""PyTorch keystroke classifiers on the raw high-passed window (channels = axes).

One trainer for every network in keytremor.models.nets. The baseline (`CNN()` with defaults) is
the original fixed recipe: 3 conv blocks, light time-shift augmentation, 40 epochs, no search.
Inputs are scaled by the training set's per-channel std. Class weights ∝ 1/sqrt(frequency)
soften the space-bar imbalance without flattening it.

Options used by the X2 candidates (keytremor/select.py):
- arch: cnn | rescnn | inception | ctx (see nets.py);
- aug: adds per-window gain (log-normal, σ 0.15), Gaussian noise (0.05 of the channel std) and a
  small time-warp (×0.92–1.08 resample, centre crop/pad) on top of the time shift;
- seeds: train that many nets with seeds seed, seed+1, ... and average their probabilities.
Device: MPS if available, else CPU (override with device=). Measured on the M5 (plan
section S): MPS is 10-40x faster than CPU for every arch here, so there is no per-arch CPU pick.
The training data stay on the device and the augmentation noise/gain and the batch order are drawn
there too (a device-side generator), so a step does no host-device copy and no sync.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from keytremor import keys
from keytremor.models import nets

N_CLASSES = len(keys.CLASSES)


def pick_device(device: str | None = None) -> torch.device:
    if device:
        return torch.device(device)
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def net(width: int = 32, cin: int = 3) -> nn.Module:
    return nets.cnn(cin, width)


def class_weights(y: np.ndarray) -> np.ndarray:
    counts = np.bincount(y, minlength=N_CLASSES).astype(np.float32)
    w = np.where(counts > 0, 1 / np.sqrt(np.maximum(counts, 1)), 0.0)
    return (w / w[counts > 0].mean()).astype(np.float32)


def warp(xb: torch.Tensor, factor: float) -> torch.Tensor:
    n, c, length = xb.shape
    new = max(2, int(round(length * factor)))
    out = F.interpolate(xb, size=new, mode="linear", align_corners=False)
    if new >= length:
        a = (new - length) // 2
        return out[:, :, a:a + length]
    a = (length - new) // 2
    return F.pad(out, (a, length - new - a))


class CNN:
    def __init__(self, epochs: int = 40, batch: int = 64, lr: float = 2e-3, shift: int = 4,
                 seed: int = 0, device: str | None = None, arch: str = "cnn", aug: bool = False,
                 seeds: int = 1):
        self.epochs, self.batch, self.lr, self.shift, self.seed = epochs, batch, lr, shift, seed
        self.arch, self.aug, self.seeds = arch, aug, seeds
        self.device = pick_device(device)
        self.scale = np.ones(3, np.float32)
        self.nets: list[nn.Module] = []

    @property
    def model(self) -> nn.Module:  # first net (kept for callers of the single-net API)
        return self.nets[0]

    def _tensor(self, x: np.ndarray) -> torch.Tensor:
        x = (np.asarray(x, np.float32) / self.scale).transpose(0, 2, 1)  # (n, C, L)
        return torch.from_numpy(np.ascontiguousarray(x)).to(self.device)

    def _augment(self, xb: torch.Tensor, gen: torch.Generator, dgen: torch.Generator) -> torch.Tensor:
        """gen (CPU) draws the scalars (shift, warp factor); dgen (on xb's device) the tensors."""
        if self.shift:
            s = int(torch.randint(-self.shift, self.shift + 1, (1,), generator=gen))
            xb = torch.roll(xb, s, dims=2)
        if not self.aug:
            return xb
        n = xb.shape[0]
        gain = torch.exp(0.15 * torch.randn(n, 1, 1, generator=dgen, device=xb.device))
        noise = 0.05 * torch.randn(xb.shape, generator=dgen, device=xb.device)
        factor = float(0.92 + 0.16 * torch.rand(1, generator=gen))
        return warp(xb * gain + noise, factor)

    def _fit_one(self, xt, yt, w, seed: int) -> nn.Module:
        torch.manual_seed(seed)
        gen = torch.Generator().manual_seed(seed)
        dgen = torch.Generator(device=self.device).manual_seed(seed)
        model = nets.build(self.arch, xt.shape[1]).to(self.device)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, self.epochs)
        loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(w, device=self.device))
        model.train()
        for _ in range(self.epochs):
            order = torch.randperm(len(yt), generator=dgen, device=self.device)
            for i in range(0, len(yt), self.batch):
                idx = order[i:i + self.batch]
                if len(idx) < 2:
                    continue
                opt.zero_grad()
                loss_fn(model(self._augment(xt[idx], gen, dgen)), yt[idx]).backward()
                opt.step()
            sched.step()
        return model.eval()

    def fit(self, x: np.ndarray, y: np.ndarray) -> "CNN":
        self.scale = np.asarray(x, np.float32).std(axis=(0, 1)) + 1e-9
        xt, yt = self._tensor(x), torch.from_numpy(np.asarray(y, np.int64)).to(self.device)
        w = class_weights(np.asarray(y))
        self.nets = [self._fit_one(xt, yt, w, self.seed + k) for k in range(self.seeds)]
        return self

    @torch.no_grad()
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        if not len(x):
            return np.zeros((0, N_CLASSES))
        xt = self._tensor(x)
        total = 0
        for m in self.nets:
            m.eval()
            total = total + torch.cat([torch.softmax(m(xt[i:i + 512]), dim=1)
                                       for i in range(0, len(xt), 512)]).cpu().numpy().astype(np.float64)
        return total / len(self.nets)

    def save(self, path: Path) -> None:
        torch.save({"states": [{k: v.cpu() for k, v in m.state_dict().items()} for m in self.nets],
                    "scale": self.scale, "epochs": self.epochs, "arch": self.arch}, path)

    @classmethod
    def load(cls, path: Path, device: str | None = None) -> "CNN":
        d = torch.load(path, map_location="cpu", weights_only=False)
        states = d.get("states") or [d["state"]]  # "state": older single-net files
        m = cls(epochs=d["epochs"], device=device, arch=d.get("arch", "cnn"))
        m.scale = np.asarray(d["scale"], np.float32)
        m.nets = []
        for s in states:
            n = nets.build(m.arch, len(m.scale))
            n.load_state_dict(s)
            m.nets.append(n.to(m.device).eval())
        return m
