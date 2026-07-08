"""Verify ONNX exports match PyTorch outputs.

Loads both encoder and decoder ONNX models, runs them with the same inputs
as the PyTorch model, and compares outputs for numerical equivalence.

Usage:
    uv run python -m tia.export.verify_onnx \
        --checkpoint ../tia_models/translation/.../checkpoint.pt \
        --config config_0.5m_params.json \
        --encoder onnx_models/encoder.onnx \
        --decoder onnx_models/decoder.onnx
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from tia.train.schema import Config, HyperParams
from tia.transformers.youtube import build_transformer

DESC = "Verify ONNX exports match PyTorch outputs"


def verify_encoder(
    checkpoint: str,
    config_file: str,
    encoder_onnx: str,
) -> None:
    import onnxruntime as ort

    device = torch.device("cpu")
    config = Config.model_validate_json(Path(config_file).read_bytes())
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    hyperparams = HyperParams(**state["hyperparams"])

    model = build_transformer(
        config.vocab_size,
        config.seq_len,
        device=device,
        **hyperparams.dict(),
    )
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    seq_len = config.seq_len
    batch_size = 1

    encoder_input = torch.randint(
        0, config.vocab_size, (batch_size, seq_len), dtype=torch.int64, device=device
    )
    encoder_mask = torch.ones(
        batch_size, 1, 1, seq_len, dtype=torch.float32, device=device
    )

    with torch.no_grad():
        pt_output = model.encode(encoder_input, encoder_mask).numpy()

    session = ort.InferenceSession(encoder_onnx)
    ort_output = session.run(
        ["encoder_output"],
        {
            "encoder_input": encoder_input.to(torch.int64).numpy(),
            "encoder_mask": encoder_mask.to(torch.int32).numpy(),
        },
    )[0]

    max_diff = np.max(np.abs(pt_output - ort_output))
    close = np.allclose(pt_output, ort_output, atol=1e-5)

    print(f"Encoder verification:")
    print(f"  Max absolute difference: {max_diff:.6e}")
    print(f"  Outputs match: {close}")
    if not close:
        print(f"  WARNING: Encoder outputs differ beyond tolerance!")


def verify_decoder(
    checkpoint: str,
    config_file: str,
    decoder_onnx: str,
) -> None:
    import onnxruntime as ort

    device = torch.device("cpu")
    config = Config.model_validate_json(Path(config_file).read_bytes())
    state = torch.load(checkpoint, map_location=device, weights_only=False)
    hyperparams = HyperParams(**state["hyperparams"])

    model = build_transformer(
        config.vocab_size,
        config.seq_len,
        device=device,
        **hyperparams.dict(),
    )
    model.load_state_dict(state["model_state_dict"])
    model.eval()

    seq_len = config.seq_len
    batch_size = 1
    d_model = hyperparams.d_model

    encoder_output = torch.randn(
        batch_size, seq_len, d_model, dtype=torch.float32, device=device
    )
    encoder_mask = torch.ones(
        batch_size, 1, 1, seq_len, dtype=torch.float32, device=device
    )
    decoder_input = torch.randint(
        0, config.vocab_size, (batch_size, 1), dtype=torch.int64, device=device
    )
    decoder_mask = torch.ones(
        batch_size, 1, 1, 1, dtype=torch.float32, device=device
    )

    with torch.no_grad():
        dec_out, _ = model.decode(encoder_output, encoder_mask, decoder_input, decoder_mask)
        pt_logits = model.project(dec_out).numpy()

    session = ort.InferenceSession(decoder_onnx)
    ort_logits = session.run(
        ["logits"],
        {
            "encoder_output": encoder_output.numpy(),
            "encoder_mask": encoder_mask.to(torch.int32).numpy(),
            "decoder_input": decoder_input.to(torch.int64).numpy(),
            "decoder_mask": decoder_mask.to(torch.int32).numpy(),
        },
    )[0]

    max_diff = np.max(np.abs(pt_logits - ort_logits))
    close = np.allclose(pt_logits, ort_logits, atol=1e-4)

    max_diff = np.max(np.abs(pt_logits - ort_logits))
    close = np.allclose(pt_logits, ort_logits, atol=1e-4)

    print(f"Decoder verification:")
    print(f"  Max absolute difference: {max_diff:.6e}")
    print(f"  Outputs match: {close}")
    if not close:
        print(f"  WARNING: Decoder outputs differ beyond tolerance!")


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
        "--encoder",
        type=str,
        default="onnx_models/encoder.onnx",
        help="Path to encoder ONNX file",
    )
    parser.add_argument(
        "--decoder",
        type=str,
        default="onnx_models/decoder.onnx",
        help="Path to decoder ONNX file",
    )
    args = parser.parse_args()

    verify_encoder(args.checkpoint, args.config, args.encoder)
    print()
    verify_decoder(args.checkpoint, args.config, args.decoder)


if __name__ == "__main__":
    main()
