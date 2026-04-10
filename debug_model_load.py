#!/usr/bin/env python
# -*- coding: utf-8 -*-

import torch
from train_proposal_optimized_models import build_model
from pathlib import Path

def debug_model_load():
    model_path = Path("forecast_outputs_proposal_opt/models/cnn_bigru_attention.pt")
    print(f"Model file exists: {model_path.exists()}")

    if not model_path.exists():
        print(f"Model file not found at: {model_path}")
        return False

    print(f"Model file size: {model_path.stat().st_size} bytes")

    try:
        print("Loading model checkpoint...")
        checkpoint = torch.load(model_path, map_location="cpu")

        print(f"Checkpoint keys: {list(checkpoint.keys())}")

        if "model_name" not in checkpoint:
            print("Warning: 'model_name' key not found in checkpoint")
            checkpoint["model_name"] = "cnn_bigru_attention"

        if "input_dim" not in checkpoint:
            print("Warning: 'input_dim' key not found in checkpoint")
            checkpoint["input_dim"] = 96

        if "seq_len" not in checkpoint:
            print("Warning: 'seq_len' key not found in checkpoint")
            checkpoint["seq_len"] = 11

        if "output_dim" not in checkpoint:
            print("Warning: 'output_dim' key not found in checkpoint")
            checkpoint["output_dim"] = 16

        if "config" not in checkpoint:
            print("Warning: 'config' key not found in checkpoint")
            checkpoint["config"] = {
                "conv_channels": 96,
                "hidden_size": 160,
                "dropout": 0.2,
                "lr": 0.0007,
                "weight_decay": 0.0001
            }

        print(f"Model name: {checkpoint['model_name']}")
        print(f"Input dim: {checkpoint['input_dim']}")
        print(f"Sequence length: {checkpoint['seq_len']}")
        print(f"Output dim: {checkpoint['output_dim']}")
        print(f"Config: {checkpoint['config']}")

        print("\nBuilding model...")
        model = build_model(
            checkpoint["model_name"],
            checkpoint["input_dim"],
            checkpoint["seq_len"],
            checkpoint["output_dim"],
            conv_channels=int(checkpoint["config"]["conv_channels"]),
            hidden_size=int(checkpoint["config"]["hidden_size"]),
            dropout=float(checkpoint["config"]["dropout"])
        )

        print("Loading model state dict...")
        model.load_state_dict(checkpoint["model_state_dict"])

        print("\nModel loaded successfully!")
        return True

    except Exception as e:
        print(f"\nError loading model: {e}")
        import traceback
        print("\nStack trace:")
        print(traceback.format_exc())
        return False

if __name__ == "__main__":
    print("Debugging model loading process...")
    print("=" * 50)

    success = debug_model_load()

    if success:
        print("\nModel loading successful")
    else:
        print("\nModel loading failed")
