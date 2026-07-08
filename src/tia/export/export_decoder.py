"""ONNX export for the Transformer decoder.

Exports the decoder portion of a trained TIA Transformer to ONNX format.
The decoder takes encoder outputs and target token IDs, and produces logits
over the vocabulary for each target position.

This export uses teacher-forcing (full sequence at once) rather than
autoregressive token-by-token generation. The autoregressive loop should
run outside ONNX on the host.

Usage:
    uv run python -m tia.export.export_decoder \
        --checkpoint ../tia_models/translation/.../checkpoint.pt \
        --config config_0.5m_params.json \
        --output onnx_models/decoder.onnx
"""

import argparse
from pathlib import Path

import torch
import torch.nn as nn

from tia.train.dataset import causal_mask
from tia.train.schema import Config, HyperParams
from tia.transformers.youtube import Transformer, build_transformer

DESC = "Export TIA Transformer decoder to ONNX"


class DecoderForONNX(nn.Module):
    """Wrapper that exposes a static-graph decoder for ONNX export.

    The original Transformer.decode() returns (output, caches) which is
    incompatible with ONNX export. This wrapper calls decode() then project()
    and returns only the logits tensor.
    """

    def __init__(self, transformer: Transformer) -> None:
        super().__init__()
        self.transformer = transformer

    def forward(
        self,
        encoder_output: torch.Tensor,
        encoder_mask: torch.Tensor,
        decoder_input: torch.Tensor,
        decoder_mask: torch.Tensor,
    ) -> torch.Tensor:
        output, _ = self.transformer.decode(
            encoder_output, encoder_mask, decoder_input, decoder_mask
        )
        return self.transformer.project(output)


def export_decoder(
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

    decoder_wrapper = DecoderForONNX(model)
    decoder_wrapper.eval()

    seq_len = config.seq_len
    batch_size = 1
    d_model = hyperparams.d_model

    encoder_output = torch.randn(
        batch_size, seq_len, d_model, dtype=torch.float32, device=device
    )
    encoder_mask = torch.ones(
        batch_size, 1, 1, seq_len, dtype=torch.int32, device=device
    )
    decoder_input = torch.randint(
        0, config.vocab_size, (batch_size, seq_len), dtype=torch.int64, device=device
    )
    decoder_mask = causal_mask(seq_len).to(torch.int32)

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        decoder_wrapper,
        (encoder_output, encoder_mask, decoder_input, decoder_mask),
        str(output_path),
        export_params=True,
        do_constant_folding=True,
        input_names=[
            "encoder_output",
            "encoder_mask",
            "decoder_input",
            "decoder_mask",
        ],
        output_names=["logits"],
        dynamic_axes={
            "decoder_input": {1: "tgt_seq_len"},
            "decoder_mask": {1: "tgt_seq_len", 2: "tgt_seq_len"},
            "logits": {1: "tgt_seq_len"},
        },
        opset_version=17,
        dynamo=False,
    )

    print(f"Decoder exported to {output_path}")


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
        default="onnx_models/decoder.onnx",
        help="Output ONNX file path",
    )
    args = parser.parse_args()
    export_decoder(args.checkpoint, args.config, args.output)


if __name__ == "__main__":
    main()
