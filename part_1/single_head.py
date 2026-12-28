# 1.3 single attention head (PyTorch)
# TODO: implement
# 1.3 single attention head (PyTorch)
import torch
from attn_mask import causal_mask
from torch import nn


class SingleHead(nn.Module):
    def __init__(self, d_model: int, d_head: int):
        super().__init__()
        self.q = nn.Linear(d_model, d_head, bias=False)
        self.k = nn.Linear(d_model, d_head, bias=False)
        self.v = nn.Linear(d_model, d_head, bias=False)

    def forward(self, x):  # x: (batch, T, d_model)
        q, k, v = self.q(x), self.k(x), self.v(x)  # each (batch, T, d_head)
        scores = q @ k.transpose(-2, -1) / k.shape[-1] ** 0.5  # (batch, T, T)
        mask = causal_mask(x.shape[1]).to(x.device)
        scores = scores.masked_fill(mask, float("-inf"))
        weights = scores.softmax(dim=-1)
        return weights @ v, weights


if __name__ == "__main__":
    torch.manual_seed(0)
    head = SingleHead(d_model=4, d_head=2)
    out, weights = head(torch.randn(1, 3, 4))
    print("out shape:", tuple(out.shape))
    print("weights:\n", weights[0])