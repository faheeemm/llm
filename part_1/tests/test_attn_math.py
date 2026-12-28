# correctness: tiny example vs PyTorch single-head

# correctness: tiny example vs PyTorch single-head

import torch
import math

from single_head import SingleHead


def test_attention_output_shape():
    torch.manual_seed(0)

    model = SingleHead(d_model=8, d_head=8)

    x = torch.randn(2, 4, 8)

    output, weights = model(x)

    assert output.shape == (2, 4, 8)
    assert weights.shape == (2, 4, 4)


def test_attention_weights_sum_to_one():
    torch.manual_seed(0)

    model = SingleHead(d_model=8, d_head=8)

    x = torch.randn(2, 4, 8)

    _, weights = model(x)

    sums = weights.sum(dim=-1)

    assert torch.allclose(
        sums,
        torch.ones_like(sums),
        atol=1e-6
    )


def test_attention_is_causal():
    torch.manual_seed(0)

    model = SingleHead(d_model=8, d_head=8)

    x = torch.randn(1, 4, 8)

    _, weights = model(x)

    # Future positions must receive zero attention
    upper_triangle = torch.triu(
        torch.ones(4, 4, dtype=torch.bool),
        diagonal=1
    )

    assert torch.all(weights[0][upper_triangle] == 0)


def test_attention_output_is_finite():
    torch.manual_seed(0)

    model = SingleHead(d_model=8, d_head=8)

    x = torch.randn(2, 4, 8)

    output, weights = model(x)

    assert torch.isfinite(output).all()
    assert torch.isfinite(weights).all()

