import numpy as np
import os

np.random.seed(42)

K = 4
M = 3
T = 10000

true_pi = np.array([0.25] * K)
true_A = np.eye(K) * 0.96 + (1 - 0.96) / (K - 1)
true_A[np.diag_indices(K)] = 0.96

true_p = np.array([
    [0.15, 0.35, 0.88],
    [0.82, 0.45, 0.10],
    [0.40, 0.75, 0.30],
    [0.18, 0.12, 0.09]
])

states = np.zeros(T, dtype=int)
states[0] = 0
for t in range(1, T):
    states[t] = np.random.choice(K, p=true_A[states[t-1]])

obs = np.random.rand(T, M) < true_p[states]

os.makedirs('data/synthetic', exist_ok=True)
np.savez('data/synthetic/synthetic.npz', obs=obs.astype(int), states=states)
print("Synthetic data generated.")