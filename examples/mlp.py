import torch
import torch.nn as nn
import torch.nn.functional as F


class MLPBlock(nn.Module):
    def __init__(self, d=512, hidden=2048):
        super().__init__()
        self.fc1 = nn.Linear(d, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.fc2 = nn.Linear(hidden, d)

    def forward(self, x):
        h = self.fc1(x)
        h = self.norm(h)
        h = F.gelu(h)
        return self.fc2(h)


if __name__ == "__main__":
    from pathlib import Path

    from ml_compiler_map.capture import capture
    from ml_compiler_map.report import summary

    torch.manual_seed(0)
    out = Path(__file__).resolve().parent.parent / "traces" / "mlp_cpu.json"
    trace = capture(MLPBlock(), torch.randn(64, 512), out=out)
    print(summary(trace))
    print(f"\nwrote {out}")
