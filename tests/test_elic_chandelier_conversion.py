from pathlib import Path

import torch

from compressai.model_config import load_file_symbol
from compressai.models.sensetime import Elic2022Chandelier


def test_elic_chandelier_converter_matches_current_state_dict() -> None:
    converter = load_file_symbol(
        "tools/checkpoints/converters/elic_chandelier.py",
        "convert_elic_chandelier_state_dict",
    )
    model = Elic2022Chandelier()
    source = {}
    for key, value in model.state_dict().items():
        if key.startswith("latent_codec.z.entropy_bottleneck."):
            source[key.removeprefix("latent_codec.z.")] = value
        elif key.startswith("latent_codec.h_a.") or key.startswith("latent_codec.h_s."):
            source[key.removeprefix("latent_codec.")] = value
        elif key.startswith("latent_codec.y.channel_context.y"):
            parts = key.split(".")
            group = parts[3]
            suffix = ".".join(parts[4:])
            source[f"cc_transforms.{int(group[1:]) - 1}.{suffix}"] = value
        elif ".context_prediction." in key:
            group = key.split(".")[3]
            suffix = key.split(".context_prediction.", 1)[1]
            source[f"context_prediction.{group[1:]}.{suffix}"] = value
        elif ".entropy_parameters." in key:
            group = key.split(".")[3]
            suffix = key.split(".entropy_parameters.", 1)[1]
            source[f"ParamAggregation.{group[1:]}.{suffix}"] = value
        elif ".gaussian_conditional." in key:
            if ".y0.y.gaussian_conditional." in key:
                suffix = key.split(".gaussian_conditional.", 1)[1]
                source[f"gaussian_conditional.{suffix}"] = value
        else:
            source[key] = value

    converted = converter(source)
    assert converted.keys() == model.state_dict().keys()
    model.load_state_dict(converted, strict=True)
