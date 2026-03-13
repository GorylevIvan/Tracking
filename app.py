from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import torch

from model import FCNRegressor


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict salaries from x_data.npy using trained FCN model.")
    parser.add_argument("x_path", type=str, help="Path to x_data.npy")
    parser.add_argument("--model-dir", type=str, default="resources")
    args = parser.parse_args()

    model_dir = Path(args.model_dir)

    x = np.load(args.x_path).astype(np.float32)
    x_scaler = joblib.load(model_dir / "x_scaler.joblib")
    y_scaler = joblib.load(model_dir / "y_scaler.joblib")

    x_scaled = x_scaler.transform(x).astype(np.float32)

    model = FCNRegressor(input_dim=x_scaled.shape[1])
    model.load_state_dict(torch.load(model_dir / "model.pt", map_location="cpu"))
    model.eval()

    with torch.no_grad():
        preds_scaled = model(torch.from_numpy(x_scaled)).numpy()

    preds = y_scaler.inverse_transform(preds_scaled).reshape(-1).astype(float)
    print(preds.tolist())


if __name__ == "__main__":
    main()
