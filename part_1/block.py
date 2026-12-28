# 1.6 Transformer block (residuals + LayerNorm)
# TODO: implement
# 1.6 Transformer block (residuals + LayerNorm)
import torch
from ffn import FeedForward
from multi_head import MultiHead
from torch import nn


class Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = MultiHead(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.ffn = FeedForward(d_model)

    def forward(self, x):
        attn_out, _ = self.attn(self.ln1(x))
        x = x + attn_out  # residual 1: tokens talk
        x = x + self.ffn(self.ln2(x))  # residual 2: each token thinks
        return x


if __name__ == "__main__":
    block = Block(d_model=8, n_heads=2)
    x = torch.randn(1, 3, 8)
    print("in:", tuple(x.shape), "out:", tuple(block(x).shape))