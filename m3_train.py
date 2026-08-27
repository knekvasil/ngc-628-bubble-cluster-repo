import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import joblib
import os
import copy

DATASET_CSV = "training_dataset.csv"
MODEL_SAVE_DIR = "emulator_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

TRAIN_ENSEMBLE = True
N_ENSEMBLE = 5
BATCH_SIZE = 256
EPOCHS = 400
LEARNING_RATE = 1e-3
EARLY_STOP_PATIENCE = 30
LR_REDUCE_PATIENCE = 10
LR_REDUCE_FACTOR = 0.5

feature_cols = [
    "R",
    "sigma_birth",
    "T_young",
    "T_old",
    "k",
    "local",
    "correlated",
    "young_old_mode",
]
target_cols = ["P_interaction", "mean_time"]
SIGMA_BIRTH_RANGE = (1, 25)

print("Loading dataset...")
df = pd.read_csv(DATASET_CSV)
X = df[feature_cols].values.astype(np.float32)
y = df[target_cols].values.astype(np.float32)

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
joblib.dump(scaler, os.path.join(MODEL_SAVE_DIR, "scaler.pkl"))
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

print(f"Train: {len(X_train)}  Val: {len(X_val)}  Test: {len(X_test)}")


def to_tensor(data):
    return torch.tensor(data, dtype=torch.float32)


X_train_t = to_tensor(X_train)
y_train_t = to_tensor(y_train)
X_val_t = to_tensor(X_val)
y_val_t = to_tensor(y_val)
X_test_t = to_tensor(X_test)
y_test_t = to_tensor(y_test)

train_dataset = TensorDataset(X_train_t, y_train_t)
val_dataset = TensorDataset(X_val_t, y_val_t)
test_dataset = TensorDataset(X_test_t, y_test_t)

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE)


class EmulatorMLP(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.GELU(),
            nn.Linear(64, 128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, output_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_single_model(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = EmulatorMLP(input_dim=X_train.shape[1], output_dim=len(target_cols))
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=LR_REDUCE_FACTOR, patience=LR_REDUCE_PATIENCE
    )

    best_val_loss = float("inf")
    best_model_state = None
    epochs_no_improve = 0

    for epoch in range(EPOCHS):
        model.train()
        train_loss = 0.0
        for batch_X, batch_y in train_loader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * batch_X.size(0)
        train_loss /= len(train_loader.dataset)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
        val_loss /= len(val_loader.dataset)

        scheduler.step(val_loss)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= EARLY_STOP_PATIENCE:
                break

    model.load_state_dict(best_model_state)
    return model


if TRAIN_ENSEMBLE:
    print(f"Training ensemble of {N_ENSEMBLE} models...")
    ensemble = []
    for i in range(N_ENSEMBLE):
        print(f"  Ensemble member {i + 1}/{N_ENSEMBLE}")
        model = train_single_model(seed=42 + i)
        ensemble.append(model)
        torch.save(
            model.state_dict(),
            os.path.join(MODEL_SAVE_DIR, f"emulator_ensemble_{i}.pt"),
        )
else:
    print("Loading pre‑trained ensemble...")
    ensemble = []
    for i in range(N_ENSEMBLE):
        model = EmulatorMLP(input_dim=len(feature_cols), output_dim=len(target_cols))
        state = torch.load(
            os.path.join(MODEL_SAVE_DIR, f"emulator_ensemble_{i}.pt"),
            map_location=torch.device("cpu"),
            weights_only=True,
        )
        model.load_state_dict(state)
        model.eval()
        ensemble.append(model)

print("\nEvaluating on test set...")
all_preds = []
for model in ensemble:
    model.eval()
    preds = []
    with torch.no_grad():
        for batch_X, _ in test_loader:
            preds.append(model(batch_X).numpy())
    all_preds.append(np.concatenate(preds, axis=0))

all_preds = np.array(all_preds)  # (N_ens, N_test, 2)
mean_pred = all_preds.mean(axis=0)
std_pred = all_preds.std(axis=0)
y_test_np = y_test_t.numpy()

rmse_P = np.sqrt(mean_squared_error(y_test_np[:, 0], mean_pred[:, 0]))
r2_P = r2_score(y_test_np[:, 0], mean_pred[:, 0])
mae_P = np.mean(np.abs(y_test_np[:, 0] - mean_pred[:, 0]))

rmse_T = np.sqrt(mean_squared_error(y_test_np[:, 1], mean_pred[:, 1]))
r2_T = r2_score(y_test_np[:, 1], mean_pred[:, 1])
mae_T = np.mean(np.abs(y_test_np[:, 1] - mean_pred[:, 1]))

print(f"P_interaction -> RMSE: {rmse_P:.4f}, R²: {r2_P:.4f}, MAE: {mae_P:.4f}")
print(f"mean_time     -> RMSE: {rmse_T:.4f}, R²: {r2_T:.4f}, MAE: {mae_T:.4f}")

print("\nModel training complete.")
