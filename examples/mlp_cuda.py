import torch
import torch.nn as nn


class MLPBlockCUDA(nn.Module):
    """The MLP block, with LayerNorm + GELU done by a hand-written CUDA kernel (ln_gelu.cu)."""

    def __init__(self, d=512, hidden=2048):
        super().__init__()
        self.fc1 = nn.Linear(d, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, d)

    def forward(self, x):
        h = self.fc1(x)
        h = torch.ops.mylib.ln_gelu(h, self.norm.weight, self.norm.bias)
        return self.fc2(h)
