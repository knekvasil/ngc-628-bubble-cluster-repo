import numpy as np
from scipy.spatial import distance_matrix
import pandas as pd

working_df = pd.read_csv("data/c_b_reg_cleaned.csv")

clusters = working_df[working_df["color"] == "red"].copy()
bubbles = working_df[working_df["color"] == "blue"].copy()

cluster_coords = clusters[["x", "y"]].to_numpy()
bubble_coords = bubbles[["x", "y"]].to_numpy()
R = bubbles["radius"].to_numpy()

D_center = distance_matrix(cluster_coords, bubble_coords)
Delta = D_center - R

sigma_shell = 0.3 * R
softness = 0.2 * sigma_shell

sigma_shell = sigma_shell.reshape(1, -1)
softness = softness.reshape(1, -1)

sig_inner = 1 / (1 + np.exp(-(Delta + sigma_shell) / softness))
sig_outer = 1 / (1 + np.exp((Delta - sigma_shell) / softness))
P_physics = sig_inner * sig_outer


def simulate_random_distances(n_rand=20000):
    xmin, xmax = working_df["x"].min(), working_df["x"].max()
    ymin, ymax = working_df["y"].min(), working_df["y"].max()
    xr = np.random.uniform(xmin, xmax, n_rand)
    yr = np.random.uniform(ymin, ymax, n_rand)
    random_points = np.vstack([xr, yr]).T
    D_center_rand = distance_matrix(random_points, bubble_coords)
    Delta_rand = D_center_rand - R
    return Delta_rand


Delta_rand = simulate_random_distances()

hist_bins = 200
hist_range = (-300, 300)
bin_edges = np.linspace(hist_range[0], hist_range[1], hist_bins + 1)
bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

P_random = np.zeros_like(Delta)
for j in range(len(R)):
    counts, _ = np.histogram(Delta_rand[:, j], bins=bin_edges, density=True)
    P_random[:, j] = np.interp(Delta[:, j], bin_centers, counts)
P_random += 1e-12

prior_physics = clusters["P_value"].fillna(0).to_numpy().reshape(-1, 1)
prior_random = 1.0 - prior_physics

P_mix = (P_physics * prior_physics) + (P_random * prior_random)
W = P_mix

W_bubble = W.sum(axis=0)
total_weight = W_bubble.sum()

p = W_bubble / total_weight
entropy = -np.sum(p * np.log2(p + 1e-12))

print(f"Mixture-model Shannon entropy: {entropy:.4f} bits")
N = len(W_bubble)
H_max = np.log2(N)
print(f"Max possible entropy: {H_max:.4f} bits")
print(f"Fraction of max entropy: {entropy / H_max:.4f}")
