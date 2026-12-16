"""Network bodies for keytremor.models.torchnet. Input (n, C, L) → logits (n, 31).

- cnn: the original 3-block 1D-CNN (baseline, unchanged).
- rescnn: 3 residual blocks (two 7-tap convs + 1x1 skip), stride-2 pooling between blocks.
- inception: InceptionTime-style (Ismail Fawaz et al. 2020), the classifier BRUTUS uses
  (arXiv 2609.21569): 3 Inception modules (bottleneck 32, kernels ~10/20/40 + max-pool branch,
  4×32 channels), a residual shortcut around them, global average pooling.
- ctx: sequence context. The input holds [previous, current, next] keystroke windows stacked on
  the channel axis; one shared CNN encoder embeds each, the 3 embeddings go to a linear head.
"""

from __future__ import annotations

import torch
from torch import nn

from keytremor import keys

N_CLASSES = len(keys.CLASSES)


def _conv_block(cin: int, cout: int) -> nn.Module:
    return nn.Sequential(nn.Conv1d(cin, cout, 7, padding=3), nn.BatchNorm1d(cout), nn.ReLU(),
                         nn.MaxPool1d(2))


def cnn_encoder(cin: int, width: int = 32) -> nn.Module:
    return nn.Sequential(_conv_block(cin, width), _conv_block(width, width),
                         _conv_block(width, 2 * width), nn.AdaptiveAvgPool1d(1), nn.Flatten())


def cnn(cin: int, width: int = 32) -> nn.Module:
    # flat Sequential: same state_dict keys as the original model, so old .pt files still load
    return nn.Sequential(*cnn_encoder(cin, width), nn.Dropout(0.3), nn.Linear(2 * width, N_CLASSES))


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.body = nn.Sequential(nn.Conv1d(cin, cout, 7, padding=3), nn.BatchNorm1d(cout), nn.ReLU(),
                                  nn.Conv1d(cout, cout, 7, padding=3), nn.BatchNorm1d(cout))
        self.skip = nn.Sequential(nn.Conv1d(cin, cout, 1), nn.BatchNorm1d(cout))

    def forward(self, x):
        return torch.relu(self.body(x) + self.skip(x))


def rescnn(cin: int, width: int = 48) -> nn.Module:
    return nn.Sequential(ResBlock(cin, width), nn.MaxPool1d(2), ResBlock(width, width), nn.MaxPool1d(2),
                         ResBlock(width, 2 * width), nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                         nn.Dropout(0.3), nn.Linear(2 * width, N_CLASSES))


class Inception(nn.Module):
    def __init__(self, cin: int, nf: int = 32, kernels=(9, 19, 39)):
        super().__init__()
        self.bottleneck = nn.Conv1d(cin, nf, 1, bias=False) if cin > 1 else nn.Identity()
        bc = nf if cin > 1 else cin
        self.convs = nn.ModuleList(nn.Conv1d(bc, nf, k, padding=k // 2, bias=False) for k in kernels)
        self.pool = nn.Sequential(nn.MaxPool1d(3, stride=1, padding=1), nn.Conv1d(cin, nf, 1, bias=False))
        self.out = nn.Sequential(nn.BatchNorm1d(nf * (len(kernels) + 1)), nn.ReLU())

    def forward(self, x):
        b = self.bottleneck(x)
        return self.out(torch.cat([c(b) for c in self.convs] + [self.pool(x)], dim=1))


class InceptionNet(nn.Module):
    def __init__(self, cin: int, nf: int = 32, depth: int = 3):
        super().__init__()
        width = 4 * nf
        self.blocks = nn.Sequential(*(Inception(cin if i == 0 else width, nf) for i in range(depth)))
        self.short = nn.Sequential(nn.Conv1d(cin, width, 1, bias=False), nn.BatchNorm1d(width))
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Dropout(0.3),
                                  nn.Linear(width, N_CLASSES))

    def forward(self, x):
        return self.head(torch.relu(self.blocks(x) + self.short(x)))


class ContextNet(nn.Module):
    def __init__(self, cin: int, width: int = 32, n_ctx: int = 3):
        super().__init__()
        assert cin % n_ctx == 0, "ctx input must stack n_ctx windows on the channel axis"
        self.n_ctx = n_ctx
        self.enc = cnn_encoder(cin // n_ctx, width)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(n_ctx * 2 * width, N_CLASSES))

    def forward(self, x):
        parts = torch.chunk(x, self.n_ctx, dim=1)
        return self.head(torch.cat([self.enc(p) for p in parts], dim=1))


ARCHS = {"cnn": cnn, "rescnn": rescnn, "inception": InceptionNet, "ctx": ContextNet}


def build(arch: str, cin: int) -> nn.Module:
    return ARCHS[arch](cin)
