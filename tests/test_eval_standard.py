import torch

from my.eval_standard import pad_to_multiple


def test_pad_to_multiple_symmetric_returns_crop_origin():
    image = torch.arange(45, dtype=torch.float32).view(1, 3, 3, 5)
    padded, original_size, crop_origin = pad_to_multiple(
        image, 4, min_input_size=8, padding="symmetric"
    )

    assert padded.shape[-2:] == (8, 8)
    assert original_size == (3, 5)
    assert crop_origin == (2, 1)
    assert torch.equal(padded[..., 2:5, 1:6], image)


def test_pad_to_multiple_defaults_to_trailing_padding():
    image = torch.ones(1, 3, 3, 5)
    padded, original_size, crop_origin = pad_to_multiple(image, 4)

    assert padded.shape[-2:] == (4, 8)
    assert original_size == (3, 5)
    assert crop_origin == (0, 0)
    assert torch.equal(padded[..., :3, :5], image)
