import pytest
import torch

from compressai.evaluation.image import (
    evaluate_image,
    measure_quality,
    pad_to_multiple,
    resolve_eval_device,
)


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


def test_pad_to_multiple_can_replicate_author_protocol_edges():
    image = torch.arange(45, dtype=torch.float32).view(1, 3, 3, 5)

    padded, _, _ = pad_to_multiple(
        image, 4, padding="trailing", padding_mode="replicate"
    )

    assert padded.shape[-2:] == (4, 8)
    assert torch.equal(padded[..., :3, :5], image)
    assert torch.equal(padded[..., :3, 5:], image[..., :3, -1:].expand(-1, -1, -1, 3))
    assert torch.equal(padded[..., 3:, :], padded[..., 2:3, :])


def test_pad_to_multiple_rejects_unknown_padding_mode():
    with pytest.raises(ValueError, match="padding_mode"):
        pad_to_multiple(torch.ones(1, 3, 3, 5), 4, padding_mode="reflect")


def test_measure_quality_can_match_official_8bit_protocol():
    image = torch.zeros(1, 3, 256, 256)
    reconstruction = torch.full_like(image, 0.001)

    rounded = measure_quality(reconstruction, image, round_to_8bit=True)

    assert rounded["psnr"] == 100.0
    assert rounded["ms_ssim"] == 1.0


def test_required_eval_device_overrides_auto_and_rejects_conflict():
    assert resolve_eval_device("auto", {"required_device": "cpu"}).type == "cpu"

    with pytest.raises(RuntimeError, match="requires --device cpu"):
        resolve_eval_device("cuda", {"required_device": "cpu"})


def test_file_container_actual_coding_counts_the_complete_container():
    class FileContainerModel(torch.nn.Module):
        def compress_file_container(self, image, original_size):
            self.reconstruction = image[..., : original_size[0], : original_size[1]]
            return b"full-container"

        def decompress_file_container(self, payload):
            assert payload == b"full-container"
            return self.reconstruction

    image = torch.rand(3, 161, 163)
    result = evaluate_image(
        FileContainerModel(),
        image,
        multiple=4,
        padding="trailing",
        padding_mode="replicate",
        actual_coding_protocol="file-container",
        mode="actual",
        device=torch.device("cpu"),
    )

    assert result["payload_bpp"] == len(b"full-container") * 8.0 / (161 * 163)
    assert result["psnr"] == 100.0


def test_file_container_can_report_model_local_estimated_rate():
    class FileContainerEstimateModel(torch.nn.Module):
        def estimate_file_container(self, image, original_size):
            reconstruction = image[..., : original_size[0], : original_size[1]]
            return reconstruction, 123.5

    image = torch.rand(3, 161, 163)
    result = evaluate_image(
        FileContainerEstimateModel(),
        image,
        multiple=4,
        padding="trailing",
        padding_mode="replicate",
        actual_coding_protocol="file-container",
        mode="estimate",
        device=torch.device("cpu"),
    )

    assert result["payload_bpp"] == 123.5 / (161 * 163)
    assert result["psnr"] == 100.0


def test_standard_actual_rate_counts_only_the_strings_tree():
    class StandardModel(torch.nn.Module):
        def compress(self, image):
            self.reconstruction = image
            return {
                "strings": [[b"y"], [b"zz"]],
                "shape": [1, 1],
                "container_note": b"not-counted",
            }

        def decompress(self, strings, shape):
            assert strings == [[b"y"], [b"zz"]]
            assert shape == [1, 1]
            return {"x_hat": self.reconstruction}

    image = torch.rand(3, 161, 163)
    result = evaluate_image(
        StandardModel(),
        image,
        multiple=1,
        mode="actual",
        device=torch.device("cpu"),
    )

    assert result["payload_bpp"] == 3 * 8.0 / (161 * 163)


def test_standard_estimated_bits_is_a_generic_forward_contract():
    class ScalarRateModel(torch.nn.Module):
        def forward(self, image):
            return {"x_hat": image, "estimated_bits": 123.5}

    image = torch.rand(3, 161, 163)
    result = evaluate_image(
        ScalarRateModel(),
        image,
        multiple=1,
        mode="estimate",
        device=torch.device("cpu"),
    )

    assert result["payload_bpp"] == 123.5 / (161 * 163)
    assert result["psnr"] == 100.0
