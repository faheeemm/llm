# causal mask helpers
# TODO: implement
# causal mask helpers
import torch


def causal_mask(T: int) -> torch.Tensor:
    """T x T bool matrix, True = hidden (a future token)."""
    return torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)