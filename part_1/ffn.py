# 1.5 feed-forward network (GELU, width = mult*d_model)
# TODO: implement
# 1.5 feed-forward network (GELU, width = mult*d_model)
import torch
from torch import nn


class FeedForward(nn.Module):
    def __init__(self, d_model: int, mult: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, mult * d_model),  # expand
            nn.GELU(),  # bend (non-linearity)
            nn.Linear(mult * d_model, d_model),  # compress
        )

    def forward(self, x):  # (B, T, d_model) -> (B, T, d_model)
        return self.net(x)


if __name__ == "__main__":
    ffn = FeedForward(d_model=8)
    x = torch.randn(1, 3, 8)
    print("in:", tuple(x.shape), "out:", tuple(ffn(x).shape))