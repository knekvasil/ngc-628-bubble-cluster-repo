import numpy as np, pandas as pd
from m3 import *

N_TEST_SAMPLES = 200
N_PAIRS_TEST = 5000
R_LIST = np.arange(10, 535, 25)

test_rows = []
for idx in range(N_TEST_SAMPLES):
    sigma_b = np.random.uniform(1, 25)
    T_y = np.random.uniform(1, 15)
    T_o = np.random.uniform(1, 15)
    k = np.random.randint(3, 31)
    local = np.random.randint(0, 2)
    corr = np.random.randint(0, 2)
    yo = np.random.randint(0, 2)
    prob, mt = run_simulation(
        R_LIST,
        N_PAIRS_TEST,
        local_sampling=bool(local),
        correlate_births=bool(corr),
        young_old_mode=bool(yo),
        sigma_birth=sigma_b,
        T_young=T_y,
        T_old=T_o,
        k_neighbors=k,
    )
    for R, p, t in zip(R_LIST, prob, mt):
        test_rows.append(
            {
                "R": R,
                "sigma_birth": sigma_b,
                "T_young": T_y,
                "T_old": T_o,
                "k": k,
                "local": local,
                "correlated": corr,
                "young_old_mode": yo,
                "P_interaction": p,
                "mean_time": t,
            }
        )
    print(f"Test {idx + 1}/{N_TEST_SAMPLES}")

pd.DataFrame(test_rows).to_csv("test_dataset.csv", index=False)
