# verifies masking behavior

# verifies masking behavior

import torch
from attn_mask import causal_mask


def test_causal_mask_shape():
    mask = causal_mask(4)

    assert mask.shape == (4, 4)


def test_causal_mask_blocks_future_tokens():
    mask = causal_mask(4)

    expected = torch.tensor([
        [False, True,  True,  True],
        [False, False, True,  True],
        [False, False, False, True],
        [False, False, False, False]
    ])

    assert torch.equal(mask, expected)


def test_causal_mask_allows_past_and_current_tokens():
    mask = causal_mask(4)

    # Lower triangle and diagonal must remain unmasked
    assert not mask[0, 0]
    assert not mask[1, 0]
    assert not mask[1, 1]
    assert not mask[3, 2]
    assert not mask[3, 3]


def test_causal_mask_dtype():
    mask = causal_mask(4)

    assert mask.dtype == torch.bool

