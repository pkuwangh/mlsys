"""PyTorch grouped GEMMs with GPU counts and router weighting after FC2."""

import torch
from torch import nn
from torch.nn import functional as F


class TorchExperts(nn.Module):
    def __init__(self, w13, w2):
        super().__init__()
        self.w13 = nn.Parameter(w13.detach())
        self.w2 = nn.Parameter(w2.detach())

    def forward(self, x, counts, scores):
        offsets = counts.cumsum(0, dtype=torch.int32)
        valid = torch.arange(x.shape[0], device=x.device) < offsets[-1]
        projected = torch._grouped_mm(x, self.w13.mT, offs=offsets)
        # Grouped GEMM leaves capacity rows beyond offsets[-1] unwritten. Mask
        # before nonlinear math so arbitrary tail values cannot poison gradients.
        projected = torch.where(valid[:, None], projected, 0)
        gate, up = projected.chunk(2, dim=-1)
        hidden = F.silu(gate) * up
        output = torch._grouped_mm(hidden, self.w2.mT, offs=offsets)
        output = torch.where(valid[:, None], output, 0)
        scores = torch.where(valid, scores, 0)
        return (output.float() * scores[:, None]).to(x.dtype)
