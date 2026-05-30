import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import os
import copy

DATASET_CSV = "training_dataset.csv"
MODEL_SAVE_DIR = "emulator_models"
PLOT_DIR = "emulator_plots"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)
os.makedirs(PLOT_DIR, exist_ok=True)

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

# Train/val/test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, test_size=0.3, random_state=42
)
X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp, test_size=0.5, random_state=42
)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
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


def train_single_model(seed, return_losses=False):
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
    train_losses = []
    val_losses = []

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
        train_losses.append(train_loss)

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)
                val_loss += loss.item() * batch_X.size(0)
        val_loss /= len(val_loader.dataset)
        val_losses.append(val_loss)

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
    if return_losses:
        return model, (train_losses, val_losses)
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
    print("Training single model...")
    model = train_single_model(seed=42)
    ensemble = [model]
    torch.save(model.state_dict(), os.path.join(MODEL_SAVE_DIR, "emulator_single.pt"))


print("Generating training loss plot...")
model_for_plot, (train_losses, val_losses) = train_single_model(
    seed=42, return_losses=True
)
epochs = range(1, len(train_losses) + 1)

plt.figure(figsize=(8, 5))
plt.plot(epochs, train_losses, label="Training loss")
plt.plot(epochs, val_losses, label="Validation loss")
plt.xlabel("Epoch")
plt.ylabel("MSE loss")
plt.title("Training and validation loss")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "training_loss.pdf"))
plt.close()
print("Training loss plot saved.")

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

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

# P_interaction
axes[0].errorbar(
    y_test_np[:, 0],
    mean_pred[:, 0],
    yerr=std_pred[:, 0] if TRAIN_ENSEMBLE else None,
    fmt="o",
    alpha=0.3,
    markersize=2,
    capsize=0,
)
axes[0].plot([0, 1], [0, 1], "k--")
axes[0].set_xlabel("True P_interaction")
axes[0].set_ylabel("Predicted P_interaction")
axes[0].set_title(f"P_interaction (RMSE={rmse_P:.3f}, R²={r2_P:.3f})")

tmax = max(y_test_np[:, 1].max(), mean_pred[:, 1].max())
axes[1].errorbar(
    y_test_np[:, 1],
    mean_pred[:, 1],
    yerr=std_pred[:, 1] if TRAIN_ENSEMBLE else None,
    fmt="o",
    alpha=0.3,
    markersize=2,
    capsize=0,
)
axes[1].plot([0, tmax], [0, tmax], "k--")
axes[1].set_xlabel("True mean_time (Myr)")
axes[1].set_ylabel("Predicted mean_time (Myr)")
axes[1].set_title(f"Mean time (RMSE={rmse_T:.3f}, R²={r2_T:.3f})")

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "pred_vs_true.pdf"))
plt.close()
print("Validation plot saved.")

print("Generating dense phase‑space map...")
fixed = {
    "T_young": 5.0,
    "T_old": 5.0,
    "k": 10,
    "local": 1,
    "correlated": 1,
    "young_old_mode": 1,
}

R_grid = np.linspace(10, 535, 200)
sig_grid = np.linspace(*SIGMA_BIRTH_RANGE, 200)
RR, SS = np.meshgrid(R_grid, sig_grid)

X_grid = np.column_stack(
    [
        RR.ravel(),
        SS.ravel(),
        np.full_like(RR.ravel(), fixed["T_young"]),
        np.full_like(RR.ravel(), fixed["T_old"]),
        np.full_like(RR.ravel(), fixed["k"]),
        np.full_like(RR.ravel(), fixed["local"]),
        np.full_like(RR.ravel(), fixed["correlated"]),
        np.full_like(RR.ravel(), fixed["young_old_mode"]),
    ]
).astype(np.float32)

X_grid_scaled = scaler.transform(X_grid)
X_grid_t = torch.tensor(X_grid_scaled, dtype=torch.float32)

grid_preds = []
for model in ensemble:
    model.eval()
    with torch.no_grad():
        pred = model(X_grid_t).numpy()
    grid_preds.append(pred)
grid_preds = np.array(grid_preds)  # (N_ens, N_grid, 2)
P_mean = grid_preds[:, :, 0].mean(axis=0).reshape(RR.shape)
P_std = grid_preds[:, :, 0].std(axis=0).reshape(RR.shape)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
c1 = axes[0].contourf(RR, SS, P_mean, levels=50, cmap="viridis")
plt.colorbar(c1, ax=axes[0], label="P_interaction (mean)")
axes[0].set_xlabel("Interaction radius R (pc)")
axes[0].set_ylabel("Birth spread σ_birth (Myr)")
axes[0].set_title("Emulator: P_interaction(R, σ_birth)")

c2 = axes[1].contourf(RR, SS, P_std, levels=50, cmap="plasma")
plt.colorbar(c2, ax=axes[1], label="Uncertainty (std)")
axes[1].set_xlabel("Interaction radius R (pc)")
axes[1].set_ylabel("Birth spread σ_birth (Myr)")
axes[1].set_title("Ensemble uncertainty")

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "phase_space_map.pdf"))
plt.close()
print("Phase-space map saved.")

print("\nAll done. Models and plots saved in:", MODEL_SAVE_DIR, PLOT_DIR)
