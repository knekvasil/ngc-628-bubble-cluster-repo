import numpy as np
import pandas as pd
import os
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter
from sklearn.neighbors import KDTree


N_PAIRS_TRAIN = 1000
N_SAMPLES = 10000
DT = 0.1
R_LIST = np.arange(10, 535, 25)

POS_FILE = "data/cluster_movement.csv"
CURVE_FILE = "data/628_rotcurv_Aniyan18.txt"
SURV_FILE = "data/P_existed_xMyr_ago_299.csv"
OUTPUT_CSV = "data/training_dataset.csv"

GALCNTX = 2211.4
GALCNTY = 3286.3
PIX2KPC = 2.220981142620127e-3

SIGMA_BIRTH_RANGE = (1, 25)
T_YOUNG_RANGE = (1, 15)
T_OLD_RANGE = (1, 15)
K_RANGE = (3, 30)

os.makedirs("plots", exist_ok=True)


def load_rotation_curve(curve_file, min_radius_kpc=0.5):
    rc = pd.read_csv(curve_file, delim_whitespace=True)
    rc = rc[rc["R"] >= min_radius_kpc].copy()
    rc_sorted = rc.sort_values("R")
    window = 101
    vrot_smooth = median_filter(rc_sorted["vrot"].values, size=window)
    return interp1d(
        rc_sorted["R"].values,
        vrot_smooth,
        kind="linear",
        bounds_error=False,
        fill_value=(vrot_smooth[0], vrot_smooth[-1]),
    )


vrot_interp = load_rotation_curve(CURVE_FILE)


def load_cluster_age_survival(surv_file):
    df = pd.read_csv(surv_file)
    age_cols = [c for c in df.columns if c.startswith("t_")]
    ages = np.array([float(c.replace("t_", "").replace("Myr", "")) for c in age_cols])
    sort_idx = np.argsort(ages)
    ages = ages[sort_idx]
    survival = df.iloc[:, sort_idx].values
    return ages, survival


def sample_birth_time_from_cluster_pdf(cluster_idx, ages, survival):
    S = survival[cluster_idx]

    if np.any(np.diff(S) > 0):
        S = np.minimum.accumulate(S)

    S0 = S[0]
    cdf = 1.0 - (S / S0)

    cdf = np.clip(cdf, 0, 1)

    u = np.random.random()
    idx = np.searchsorted(cdf, u)
    idx = min(idx, len(ages) - 1)
    return ages[idx]


def omega_at_position(x_pix, y_pix, rotation_sign=-1):
    dx = x_pix - GALCNTX
    dy = y_pix - GALCNTY
    r_pix = np.hypot(dx, dy)
    r_kpc = r_pix * PIX2KPC
    vrot_kms = vrot_interp(r_kpc)
    kmps_to_pix_per_Myr = (3.15576e13 / 3.086e16) / PIX2KPC
    vrot_pix = vrot_kms * kmps_to_pix_per_Myr
    with np.errstate(divide="ignore", invalid="ignore"):
        omega = np.divide(vrot_pix, r_pix, out=np.zeros_like(r_pix), where=r_pix > 0)
    return rotation_sign * omega, vrot_kms, r_kpc


def rotate_position(x, y, omega, delta_t):
    theta = omega * delta_t
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    dx = x - GALCNTX
    dy = y - GALCNTY
    return GALCNTX + dx * cos_t - dy * sin_t, GALCNTY + dx * sin_t + dy * cos_t


df_surv = pd.read_csv(SURV_FILE)
times_str = [c.replace("t_", "").replace("Myr", "") for c in df_surv.columns]
times = np.array([float(t) for t in times_str])
sort_idx = np.argsort(times)
times = times[sort_idx]
P_exist = df_surv.iloc[:, sort_idx].mean(axis=0).values
TIME_MAX_SURV = times.max()
BIRTH_TIME_MAX = TIME_MAX_SURV
P_norm = P_exist / P_exist[0]
death_pdf = -np.diff(P_norm, prepend=1.0)
death_pdf = np.clip(death_pdf, 0, None)
death_pdf /= death_pdf.sum()


def sample_lifetime():
    return np.random.choice(times, p=death_pdf)


df_pos = pd.read_csv(POS_FILE)
x0 = df_pos["x0"].values
y0 = df_pos["y0"].values
positions = np.column_stack([x0, y0])
n_clusters = len(positions)
tree = KDTree(positions)

ages, survival = load_cluster_age_survival(SURV_FILE)


def sample_birth_time_uniform():
    return np.random.uniform(0, BIRTH_TIME_MAX)


def sample_birth_time_correlated(ref_birth, sigma):
    t = ref_birth + np.random.normal(0, sigma)
    return np.clip(t, 0, BIRTH_TIME_MAX)


def sample_position_global():
    idx = np.random.randint(n_clusters)
    return positions[idx].copy()


def sample_position_local(ref_idx, k):
    dist, ind = tree.query(positions[ref_idx].reshape(1, -1), k=k + 1)
    neighbors = ind[0][1:]
    if len(neighbors) == 0:
        return sample_position_global()
    chosen = np.random.choice(neighbors)
    return positions[chosen].copy()


def sample_cluster(cluster_idx=None, pos=None, birth_time=None):
    if cluster_idx is None:
        cluster_idx = np.random.randint(n_clusters)

    if pos is None:
        pos = positions[cluster_idx].copy()

    omega, _, _ = omega_at_position(pos[0], pos[1])

    if birth_time is None:
        birth_time = sample_birth_time_from_cluster_pdf(cluster_idx, ages, survival)

    lifetime = sample_lifetime()
    return pos, omega, birth_time, lifetime


def interaction_time_rotation(c1, c2, R, T_young, T_old, young_old_mode=True):
    (x1, y1), om1, b1, T1 = c1
    (x2, y2), om2, b2, T2 = c2

    t_start = max(b1, b2)
    t_end = min(b1 + T1, b2 + T2)
    if t_end <= t_start:
        return 0.0

    t_local = np.arange(t_start, t_end + DT, DT)
    if len(t_local) == 0:
        return 0.0

    dt1 = t_local - b1
    dt2 = t_local - b2
    x1_t, y1_t = rotate_position(x1, y1, om1, dt1)
    x2_t, y2_t = rotate_position(x2, y2, om2, dt2)

    dist = np.sqrt((x1_t - x2_t) ** 2 + (y1_t - y2_t) ** 2)
    close = dist < R

    if not young_old_mode:
        return np.sum(close) * DT

    age1 = t_local - b1
    age2 = t_local - b2
    young1 = age1 < T_young
    old1 = (T1 - age1) < T_old
    young2 = age2 < T_young
    old2 = (T2 - age2) < T_old
    valid_pair = (young1 & old2) | (young2 & old1)
    final = close & valid_pair
    return np.sum(final) * DT


def run_simulation(
    R_list,
    n_pairs,
    local_sampling=False,
    correlate_births=False,
    young_old_mode=True,
    sigma_birth=10.0,
    T_young=5.0,
    T_old=5.0,
    k_neighbors=10,
):
    prob = np.zeros(len(R_list))
    mean_t = np.zeros(len(R_list))

    for i, R in enumerate(R_list):
        tvals = []
        for _ in range(n_pairs):
            if local_sampling:
                idx_i = np.random.randint(n_clusters)
                pos1 = positions[idx_i].copy()
                pos2 = sample_position_local(idx_i, k_neighbors)
                c1 = sample_cluster(pos=pos1)
                b1 = c1[2]
                if correlate_births:
                    b2 = sample_birth_time_correlated(b1, sigma_birth)
                else:
                    b2 = sample_birth_time_uniform()
                c2 = sample_cluster(pos=pos2, birth_time=b2)
            else:
                c1 = sample_cluster()
                c2 = sample_cluster()

            t_int = interaction_time_rotation(c1, c2, R, T_young, T_old, young_old_mode)
            tvals.append(t_int)

        tvals = np.array(tvals)
        prob[i] = np.mean(tvals > 0)
        interacting = tvals[tvals > 0]
        mean_t[i] = interacting.mean() if len(interacting) > 0 else 0.0

    return prob, mean_t


def sample_random_params():
    sigma_b = np.random.uniform(*SIGMA_BIRTH_RANGE)
    T_y = np.random.uniform(*T_YOUNG_RANGE)
    T_o = np.random.uniform(*T_OLD_RANGE)
    k = np.random.randint(*K_RANGE)
    local = np.random.randint(0, 2)
    corr = np.random.randint(0, 2)
    yo = np.random.randint(0, 2)
    R = np.random.uniform(10, 535)
    return sigma_b, T_y, T_o, k, local, corr, yo, R


print(f"Generating dataset ({N_SAMPLES}): ...")
rows = []
for idx in range(N_SAMPLES):
    sigma_b, T_y, T_o, k, local, corr, yo, R = sample_random_params()
    prob, mt = run_simulation(
        [R],
        N_PAIRS_TRAIN,
        local_sampling=bool(local),
        correlate_births=bool(corr),
        young_old_mode=bool(yo),
        sigma_birth=sigma_b,
        T_young=T_y,
        T_old=T_o,
        k_neighbors=k,
    )
    rows.append(
        {
            "R": R,
            "sigma_birth": sigma_b,
            "T_young": T_y,
            "T_old": T_o,
            "k": k,
            "local": local,
            "correlated": corr,
            "young_old_mode": yo,
            "P_interaction": prob[0],
            "mean_time": mt[0],
        }
    )
    if (idx + 1) % 100 == 0:
        print(f"  {idx + 1}/{N_SAMPLES} done")

df = pd.DataFrame(rows)
df.to_csv(OUTPUT_CSV, index=False)
print(f"Dataset saved to {OUTPUT_CSV} ({len(df)} rows)")
print("Done.")

