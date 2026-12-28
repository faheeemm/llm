
import torch
from part_1.block import Block


def test_block_output_shape():
    block = Block(d_model=8, n_heads=2)
    x = torch.randn(2, 5, 8)

    output = block(x)

    assert output.shape == x.shape


def test_block_output_is_finite():
    block = Block(d_model=8, n_heads=2)
    x = torch.randn(2, 5, 8)

    output = block(x)

    assert torch.isfinite(output).all()


def test_block_supports_batch_size_one():
    block = Block(d_model=8, n_heads=2)
    x = torch.randn(1, 3, 8)

    output = block(x)

    assert output.shape == (1, 3, 8)


def test_block_backward_pass():
    block = Block(d_model=8, n_heads=2)
    x = torch.randn(2, 5, 8, requires_grad=True)

    output = block(x)
    loss = output.mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()
