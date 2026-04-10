#!/usr/bin/env python
# -*- coding: utf-8 -*-

import torch
from train_proposal_optimized_models import build_model
from pathlib import Path

def test_cnn_model_load():
    model_path = Path("forecast_outputs_proposal_opt/models/cnn.pt")

    print("Testing CNN model loading...")
    print("Model file exists:", model_path.exists())
    if model_path.exists():
        print("Model file size:", model_path.stat().st_size, "bytes")

    try:
        print("Loading checkpoint...")
        checkpoint = torch.load(model_path, map_location="cpu")

        print("\nCheckpoint contents:")
        for key in sorted(checkpoint.keys()):
            print(f"{key}: {type(checkpoint[key])}")

        print("\nBuilding model...")
        model = build_model(
            "cnn",
            checkpoint["input_dim"],
            checkpoint["seq_len"],
            checkpoint["output_dim"],
            conv_channels=int(checkpoint["config"]["conv_channels"]),
            hidden_size=int(checkpoint["config"]["hidden_size"]),
            dropout=float(checkpoint["config"]["dropout"])
        )

        print("Loading state dict...")
        model.load_state_dict(checkpoint["model_state_dict"])
        print("Model loaded successfully!")

        return True

    except Exception as e:
        print(f"\nError: {e}")
        import traceback
        print(traceback.format_exc())
        return False

if __name__ == "__main__":
    test_cnn_model_load()
