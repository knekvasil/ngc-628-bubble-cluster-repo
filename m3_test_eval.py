import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import torch
from m3_train import *

TEST_CSV = "test_dataset.csv"
MODEL_DIR = "emulator_models"
N_ENSEMBLE = 5
PLOT_DIR = "emulator_plots"
os.makedirs(PLOT_DIR, exist_ok=True)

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

df_test = pd.read_csv(TEST_CSV)
X_test = df_test[feature_cols].values.astype(np.float32)
y_test = df_test[target_cols].values.astype(np.float32)

df_train = pd.read_csv("training_dataset.csv")
X_train = df_train[feature_cols].values.astype(np.float32)
scaler = StandardScaler()
scaler.fit(X_train)

X_test_scaled = scaler.transform(X_test)
X_test_t = torch.tensor(X_test_scaled, dtype=torch.float32)

ensemble = []
for i in range(N_ENSEMBLE):
    model = EmulatorMLP(input_dim=len(feature_cols), output_dim=len(target_cols))
    model.load_state_dict(
        torch.load(f"{MODEL_DIR}/emulator_ensemble_{i}.pt", map_location="cpu")
    )
    model.eval()
    ensemble.append(model)

all_preds = []
for model in ensemble:
    with torch.no_grad():
        pred = model(X_test_t).numpy()
    all_preds.append(pred)
all_preds = np.array(all_preds)  # (N_ens, N_test, 2)
mean_pred = all_preds.mean(axis=0)
std_pred = all_preds.std(axis=0)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

res_P = y_test[:, 0] - mean_pred[:, 0]
res_T = y_test[:, 1] - mean_pred[:, 1]

axes[0].hist(res_P, bins=40, color="steelblue", edgecolor="k", alpha=0.7)
axes[0].axvline(0, color="red", linestyle="--")
axes[0].set_xlabel("Residual (True - Predicted)")
axes[0].set_ylabel("Count")
axes[0].set_title("P_interaction residuals")
axes[0].grid(alpha=0.3)

axes[1].hist(res_T, bins=40, color="darkorange", edgecolor="k", alpha=0.7)
axes[1].axvline(0, color="red", linestyle="--")
axes[1].set_xlabel("Residual (True - Predicted)")
axes[1].set_ylabel("Count")
axes[1].set_title("Mean interaction time residuals")
axes[1].grid(alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "residual_histograms.pdf"))
plt.close()
print("Residual histograms saved.")

rmse_P = np.sqrt(mean_squared_error(y_test[:, 0], mean_pred[:, 0]))
r2_P = r2_score(y_test[:, 0], mean_pred[:, 0])
mae_P = np.mean(np.abs(y_test[:, 0] - mean_pred[:, 0]))

rmse_T = np.sqrt(mean_squared_error(y_test[:, 1], mean_pred[:, 1]))
r2_T = r2_score(y_test[:, 1], mean_pred[:, 1])
mae_T = np.mean(np.abs(y_test[:, 1] - mean_pred[:, 1]))

print(f"Test set metrics:")
print(f"P_interaction -> RMSE: {rmse_P:.4f}, R²: {r2_P:.4f}, MAE: {mae_P:.4f}")
print(f"mean_time     -> RMSE: {rmse_T:.4f}, R²: {r2_T:.4f}, MAE: {mae_T:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

axes[0].errorbar(
    y_test[:, 0],
    mean_pred[:, 0],
    yerr=std_pred[:, 0],
    fmt="o",
    alpha=0.3,
    markersize=2,
    capsize=0,
)
axes[0].plot([0, 1], [0, 1], "k--")
axes[0].set_xlabel("True P_interaction")
axes[0].set_ylabel("Predicted P_interaction")
axes[0].set_title(f"P_interaction (RMSE={rmse_P:.3f}, R²={r2_P:.3f})")

axes[1].errorbar(
    y_test[:, 1],
    mean_pred[:, 1],
    yerr=std_pred[:, 1],
    fmt="o",
    alpha=0.3,
    markersize=2,
    capsize=0,
)
tmax = max(y_test[:, 1].max(), mean_pred[:, 1].max())
axes[1].plot([0, tmax], [0, tmax], "k--")
axes[1].set_xlabel("True mean_time (Myr)")
axes[1].set_ylabel("Predicted mean_time (Myr)")
axes[1].set_title(f"Mean time (RMSE={rmse_T:.3f}, R²={r2_T:.3f})")

plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/pred_vs_true.pdf")
plt.close()


group_cols = [
    "sigma_birth",
    "T_young",
    "T_old",
    "k",
    "local",
    "correlated",
    "young_old_mode",
]
param_df = df_test[group_cols].drop_duplicates()

param_stats = []
for _, row in param_df.iterrows():
    mask = (df_test[group_cols].values == row.values).all(axis=1)
    if mask.sum() == 21:
        P_vals = y_test[mask][:, 0]
        param_stats.append((P_vals.max(), P_vals.mean(), row))
param_stats.sort(key=lambda x: x[0], reverse=True)

if len(param_stats) >= 3:
    selected = [
        param_stats[0][2],
        param_stats[len(param_stats) // 2][2],
        param_stats[-1][2],
    ]
else:
    selected = [p[2] for p in param_stats[:3]]

colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

fig, ax = plt.subplots(figsize=(9, 5.5))
for idx, row in enumerate(selected):
    mask = (df_test[group_cols].values == row.values).all(axis=1)
    R_vals = df_test.loc[mask, "R"].values
    y_sub = y_test[mask]
    pred_sub = mean_pred[mask]
    std_sub = std_pred[mask]

    order = np.argsort(R_vals)
    R_vals = R_vals[order]
    y_sub = y_sub[order]
    pred_sub = pred_sub[order]
    std_sub = std_sub[order]

    c = colors[idx]

    ax.plot(
        R_vals, y_sub[:, 0], "-", color=c, markersize=5, label=f"True (set {idx + 1})"
    )
    ax.fill_between(
        R_vals,
        pred_sub[:, 0] - std_sub[:, 0],
        pred_sub[:, 0] + std_sub[:, 0],
        color=c,
        alpha=0.15,
    )
    ax.plot(
        R_vals, pred_sub[:, 0], "--", color=c, lw=2, label=f"Emulator (set {idx + 1})"
    )

ax.set_xlabel("Interaction radius R (pc)")
ax.set_ylabel("P_interaction")
ax.set_title("Emulator recovery of P(R) for three representative parameter sets")
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(PLOT_DIR, "P_vs_R_recovery.pdf"))
plt.close()
print("Plots saved in", PLOT_DIR)
