# HH.ru Salary Regression with Neural Network and MLflow

## MLflow Configuration

MLflow tracking server:

- http://kamnsv.com:55000/

Experiment name:

- LIne Regression HH

Model naming format:

- <FIO>_fcn

Example:

- ivanov_ivan_fcn

Where:

- <FIO> — your surname and name in latin
- fcn — architecture type (Fully Connected Network)

---


## Installation

Create virtual environment:

python -m venv venv

Activate environment

Windows:

venv\Scripts\activate

Linux / Mac:

source venv/bin/activate

Install dependencies:

pip install -r requirements.txt

Main dependencies:

- numpy
- scikit-learn
- torch
- mlflow
- joblib

---

## Training the Model

Run training:

python train.py path/to/x_data.npy path/to/y_data.npy --fio ivanov_ivan

During training the following is logged to MLflow:

- model parameters
- train loss
- validation loss
- test metrics
- trained model
- scalers

After training finishes, the console prints:

RUN_ID: <run_id>
r2_score_test: <value>
Model name: <fio>_fcn

The RUN_ID must be submitted as part of the assignment.

---

## Metric Logged to MLflow

The main metric used for evaluation is:

r2_score_test

Example implementation:

from sklearn.metrics import r2_score
r2 = r2_score(y_test, y_pred)
mlflow.log_metric("r2_score_test", r2)

This metric is calculated on the test dataset.

---

## Model Architecture

The model is a Fully Connected Neural Network (FCN).

Architecture:

Input layer
→ Linear(input_dim → 256)
→ ReLU
→ BatchNorm
→ Dropout
→ Linear(256 → 128)
→ ReLU
→ BatchNorm
→ Dropout
→ Linear(128 → 64)
→ ReLU
→ Linear(64 → 1)

Loss function:

MSELoss

Optimizer:

Adam

---

## Running Inference

After training, the model can be used for prediction:

python app.py path/to/x_data.npy

The script loads:

- trained model
- feature scaler
- target scaler

and outputs predicted salaries.

---

## Experiment Tracking

All experiments are logged to MLflow:

- parameters
- metrics
- artifacts
- trained model

Each run receives a unique RUN_ID.

The run with the maximum r2_score_test should be reported in the assignment.

---

## Code Quality

The project follows common industry practices:

- modular project structure
- separation of model / data / training logic
- type hints
- docstrings
- reproducible experiments
- experiment tracking with MLflow

---

## Technologies Used

- Python
- PyTorch
- NumPy
- scikit-learn
- MLflow
- Joblib
