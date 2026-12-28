# 1.1 positional encodings (learned + sinusoidal)
# TODO: implement

# 1.1 positional encodings (learned + sinusoidal)

import torch
from torch import nn


class LearnedPositionalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()

        self.table = nn.Embedding(max_len, d_model)

    def forward(self, x):
        # x shape: (B, T, d_model)
        positions = torch.arange(x.shape[1], device=x.device)

        return x + self.table(positions)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, max_len: int, d_model: int):
        super().__init__()

        if d_model % 2 != 0:
            raise ValueError("d_model must be even")

        pos = torch.arange(max_len).unsqueeze(1).float()

        freq = 10000 ** (
            -torch.arange(0, d_model, 2).float() / d_model
        )

        table = torch.zeros(max_len, d_model)

        table[:, 0::2] = torch.sin(pos * freq)
        table[:, 1::2] = torch.cos(pos * freq)

        self.register_buffer("table", table)

    def forward(self, x):
        return x + self.table[:x.shape[1]]


if __name__ == "__main__":

    x = torch.zeros(1, 3, 4)

    print(
        "sinusoidal:\n",
        SinusoidalPositionalEncoding(16, 4)(x)[0]
    )

    print(
        "learned shape:",
        tuple(LearnedPositionalEncoding(16, 4)(x).shape)
    )
