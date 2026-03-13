from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class DataSplit:
    x_train: np.ndarray
    x_val: np.ndarray
    x_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    x_scaler: StandardScaler
    y_scaler: StandardScaler


def prepare_data(
    x_path: str,
    y_path: str,
    test_size: float = 0.2,
    val_size: float = 0.2,
    random_state: int = 42,
) -> DataSplit:
    """
    Загружает x_data.npy и y_data.npy, делит данные на train/val/test,
    масштабирует признаки и таргет.
    """
    x = np.load(x_path).astype(np.float32)
    y = np.load(y_path).astype(np.float32).reshape(-1, 1)

    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x,
        y,
        test_size=test_size,
        random_state=random_state,
    )

    val_relative = val_size / (1.0 - test_size)

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=val_relative,
        random_state=random_state,
    )

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    x_train = x_scaler.fit_transform(x_train).astype(np.float32)
    x_val = x_scaler.transform(x_val).astype(np.float32)
    x_test = x_scaler.transform(x_test).astype(np.float32)

    y_train = y_scaler.fit_transform(y_train).astype(np.float32)
    y_val = y_scaler.transform(y_val).astype(np.float32)
    y_test = y_scaler.transform(y_test).astype(np.float32)

    return DataSplit(
        x_train=x_train,
        x_val=x_val,
        x_test=x_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        x_scaler=x_scaler,
        y_scaler=y_scaler,
    )


def save_scalers(x_scaler: StandardScaler, y_scaler: StandardScaler, out_dir: str) -> None:
    joblib.dump(x_scaler, f"{out_dir}/x_scaler.joblib")
    joblib.dump(y_scaler, f"{out_dir}/y_scaler.joblib")
    