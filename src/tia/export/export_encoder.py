"""ONNX export for the Transformer encoder.

Exports the encoder portion of a trained TIA Transformer to ONNX format.
The encoder takes token IDs and an attention mask, and produces contextualized
representations for each token.

Usage:
    uv run python -m tia.export.export_encoder \
        --checkpoint ../tia_models/translation/.../checkpoint.pt \
        --config config_0.5m_params.json \
        --output onnx_models/encoder.onnx
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from tia.train.schema import Config, HyperParams
from tia.transformers.youtube import Transformer, build_transformer

DESC = "Export TIA Transformer encoder to ONNX"


class EncoderForONNX(nn.Module):
    """Wrapper that exposes encoder-only forward pass for ONNX export."""

    def __init__(self, transformer: Transformer) -> None:
        super().__init__()
        self.transformer = transformer

    def forward(
        self,
        encoder_input: torch.Tensor,
        encoder_mask: torch.Tensor,
    ) -> torch.Tensor:
        return self.transformer.encode(encoder_input, encoder_mask)


def export_encoder(
    checkpoint: str,
    config_file: str,
    output: str,
) -> None:
    device = torch.device("cpu")

    config = Config.model_validate_json(Path(config_file).read_bytes())
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    hyperparams = HyperParams(**state["hyperparams"])

    model = build_transformer(
        config.vocab_size,
        config.seq_len,
        device=device,
        **hyperparams.model_dump(),
    )
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    encoder_wrapper = EncoderForONNX(model)
    encoder_wrapper.eval()

    seq_len = config.seq_len
    batch_size = 1

    encoder_input = torch.randint(
        0, config.vocab_size, (batch_size, seq_len), dtype=torch.int64, device=device
    )
    encoder_mask = torch.ones(
        batch_size, 1, 1, seq_len, dtype=torch.int32, device=device
    )

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        encoder_wrapper,
        (encoder_input, encoder_mask),
        str(output_path),
        export_params=True,
        do_constant_folding=True,
        input_names=["encoder_input", "encoder_mask"],
        output_names=["encoder_output"],
        opset_version=17,
        dynamo=False,
    )

    print(f"Encoder exported to {output_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=DESC)
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to .pt checkpoint file",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config_0.5m_params.json",
        help="Path to config JSON file",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="onnx_models/encoder.onnx",
        help="Output ONNX file path",
    )
    args = parser.parse_args()
    export_encoder(args.checkpoint, args.config, args.output)


if __name__ == "__main__":
    main()
