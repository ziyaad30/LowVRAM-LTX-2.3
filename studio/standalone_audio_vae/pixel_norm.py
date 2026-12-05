# SPDX-License-Identifier: GPL-3.0-or-later
# Adapted from ComfyUI (https://github.com/Comfy-Org/ComfyUI), GPL-3.0.
# Audio DSP helpers are adapted from TorchAudio and retain their BSD-2-Clause notice.
import torch
from torch import nn


class PixelNorm(nn.Module):
    def __init__(self, dim=1, eps=1e-8):
        super(PixelNorm, self).__init__()
        self.dim = dim
        self.eps = eps

    def forward(self, x):
        return x / torch.sqrt(torch.mean(x**2, dim=self.dim, keepdim=True) + self.eps)
