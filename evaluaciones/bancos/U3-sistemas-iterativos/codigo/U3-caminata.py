# Caminata aleatoria: probabilidad de llegar primero al extremo x0
# P_i = a*P_(i-1) + (1-a)*P_(i+1), P_0 = 1, P_n = 0
import numpy as np


def sistema(n, a=0.5):
    m = n - 1                        # incógnitas P_1 ... P_(n-1)
    A = np.eye(m)
    r = np.zeros(m)
    for i in range(m):
        if i > 0:
            A[i, i - 1] = -a
        if i < m - 1:
            A[i, i + 1] = -(1 - a)
    r[0] = a                         # viene de P_0 = 1
    return A, r


def gauss_seidel(A, r, tol=1e-8, nmax=200000):
    x = np.zeros(len(r))
    for k in range(1, nmax + 1):
        viejo = x.copy()
        for i in range(len(r)):
            s = r[i] - A[i, :i] @ x[:i] - A[i, i + 1:] @ x[i + 1:]
            x[i] = s / A[i, i]
        if np.max(np.abs(x - viejo)) < tol:
            return x, k
    return x, nmax


for a in [0.5, 1 / 3]:
    for n in [10, 50]:
        A, r = sistema(n, a)
        P, k = gauss_seidel(A, r)
        err = np.max(np.abs(P - np.linalg.solve(A, r)))
        print(f"a = {a:.3f}  n = {n:2d} iter = {k:5d} P_1 = {P[0]:.6f}"
              f"  P_(n/2) = {P[n // 2 - 1]:.6f}  error = {err:.1e}")
