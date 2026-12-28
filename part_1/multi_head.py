# 1.4 multi-head attention (with shape tracing)
# TODO: implement
# 1.4 multi-head attention (with shape tracing)
import torch
from attn_mask import causal_mask
from torch import nn


class MultiHead(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must divide evenly into heads"
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)  # all heads at once
        self.proj = nn.Linear(d_model, d_model, bias=False)  # mixes the heads

    def forward(self, x, trace: bool = False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)  # each (B, T, C)

        def split(t):  # (B, T, C) -> (B, heads, T, d_head)
            return t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q, k, v = split(q), split(k), split(v)
        scores = q @ k.transpose(-2, -1) / self.d_head**0.5  # (B, heads, T, T)
        scores = scores.masked_fill(causal_mask(T).to(x.device), float("-inf"))
        weights = scores.softmax(dim=-1)
        out = weights @ v  # (B, heads, T, d_head)
        joined = out.transpose(1, 2).contiguous().view(B, T, C)  # glue heads back

        if trace:
            for name, t in [("x", x), ("q per head", q), ("weights", weights),
                            ("out per head", out), ("joined", joined)]:
                print(f"{name:<13}{tuple(t.shape)}")

        return self.proj(joined), weights


if __name__ == "__main__":
    torch.manual_seed(0)
    mha = MultiHead(d_model=8, n_heads=2)
    out, _ = mha(torch.randn(1, 3, 8), trace=True)
    print(f"{'output':<13}{tuple(out.shape)}")