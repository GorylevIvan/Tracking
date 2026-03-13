from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Tuple

import joblib
import mlflow
import mlflow.pytorch
import numpy as np
import torch
from sklearn.metrics import mean_squared_error, r2_score
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from data_utils import prepare_data, save_scalers
from model import FCNRegressor


MLFLOW_TRACKING_URI = "http://kamnsv.com:55000/"
MLFLOW_EXPERIMENT_NAME = "LIne Regression HH"


def create_dataloaders(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    batch_size: int,
) -> Tuple[DataLoader, DataLoader]:
    train_ds = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train),
    )
    val_ds = TensorDataset(
        torch.from_numpy(x_val),
        torch.from_numpy(y_val),
    )

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: Adam,
    device: torch.device,
) -> float:
    model.train()
    losses = []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        optimizer.zero_grad()
        preds = model(x_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    return float(np.mean(losses))


@torch.no_grad()
def evaluate_scaled_loss(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> float:
    model.eval()
    losses = []

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(device)
        y_batch = y_batch.to(device)

        preds = model(x_batch)
        loss = criterion(preds, y_batch)
        losses.append(loss.item())

    return float(np.mean(losses))


@torch.no_grad()
def predict(
    model: nn.Module,
    x: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    model.eval()
    x_tensor = torch.from_numpy(x).to(device)
    preds = model(x_tensor).cpu().numpy()
    return preds


def main() -> None:
    parser = argparse.ArgumentParser(description="Train FCN regressor with MLflow tracking.")
    parser.add_argument("x_path", type=str, help="Path to x_data.npy")
    parser.add_argument("y_path", type=str, help="Path to y_data.npy")
    parser.add_argument("--fio", type=str, required=True, help="FIO in latin, e.g. gorylev_ivan")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--out-dir", type=str, default="resources")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    model_name = f"{args.fio.lower()}_fcn"

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    split = prepare_data(args.x_path, args.y_path)
    save_scalers(split.x_scaler, split.y_scaler, args.out_dir)

    train_loader, val_loader = create_dataloaders(
        split.x_train,
        split.y_train,
        split.x_val,
        split.y_val,
        args.batch_size,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FCNRegressor(input_dim=split.x_train.shape[1]).to(device)

    criterion = nn.MSELoss()
    optimizer = Adam(model.parameters(), lr=args.lr)

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0

    with mlflow.start_run(run_name = model_name) as run:
        mlflow.set_tag("model_name", model_name)
        mlflow.set_tag("model_type", "FCN")
        mlflow.set_tag("framework", "PyTorch")

        mlflow.log_params(
            {
                "input_dim": split.x_train.shape[1],
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "learning_rate": args.lr,
                "patience": args.patience,
                "model_name": model_name,
                "architecture": "FCN",
            }
        )

        for epoch in range(1, args.epochs + 1):
            train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_loss = evaluate_scaled_loss(model, val_loader, criterion, device)

            mlflow.log_metric("train_loss", train_loss, step=epoch)
            mlflow.log_metric("val_loss", val_loss, step=epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = model.state_dict()
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if epochs_without_improvement >= args.patience:
                break

        if best_state is not None:
            model.load_state_dict(best_state)

        y_pred_test_scaled = predict(model, split.x_test, device)
        y_pred_test = split.y_scaler.inverse_transform(y_pred_test_scaled).reshape(-1)
        y_test = split.y_scaler.inverse_transform(split.y_test).reshape(-1)

        mse_test = mean_squared_error(y_test, y_pred_test)
        rmse_test = float(np.sqrt(mse_test))
        r2_test = r2_score(y_test, y_pred_test)

        mlflow.log_metric("mse_test", float(mse_test))
        mlflow.log_metric("rmse_test", rmse_test)
        mlflow.log_metric("r2_score_test", float(r2_test))

        model_path = Path(args.out_dir) / "model.pt"
        torch.save(model.state_dict(), model_path)
        joblib.dump(split.x_scaler, Path(args.out_dir) / "x_scaler.joblib")
        joblib.dump(split.y_scaler, Path(args.out_dir) / "y_scaler.joblib")

        mlflow.log_artifact(str(model_path))
        mlflow.log_artifact(str(Path(args.out_dir) / "x_scaler.joblib"))
        mlflow.log_artifact(str(Path(args.out_dir) / "y_scaler.joblib"))

        try:
            mlflow.pytorch.log_model(
                pytorch_model=model,
                artifact_path="model",
                registered_model_name=model_name,
            )
        except Exception:
            mlflow.pytorch.log_model(
                pytorch_model=model,
                artifact_path="model",
            )

        print(f"RUN_ID: {run.info.run_id}")
        print(f"r2_score_test: {r2_test:.6f}")
        print(f"Model name: {model_name}")


if __name__ == "__main__":
    main()
