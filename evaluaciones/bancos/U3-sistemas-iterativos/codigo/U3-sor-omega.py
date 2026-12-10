# SOR: número de iteraciones según el factor de relajación w
import numpy as np


def sor(A, b, w, tol=1e-6, nmax=500):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    x = np.zeros(n)
    for k in range(1, nmax + 1):
        viejo = x.copy()
        for i in range(n):
            s = b[i] - A[i, :i] @ x[:i] - A[i, i + 1:] @ x[i + 1:]
            x[i] = (1 - w) * x[i] + w * s / A[i, i]
        if np.max(np.abs(x - viejo)) < tol:
            return x, k
    return x, nmax


A = np.array([[10, -1, 0], [-1, 10, -2], [0, -2, 10]], float)
b = [9, 7, 6]

# w óptimo teórico (matriz tridiagonal y definida positiva)
D = np.diag(np.diag(A))
Tj = np.linalg.solve(D, D - A)              # matriz de Jacobi
rho = max(abs(np.linalg.eigvals(Tj)))
w_opt = 2 / (1 + np.sqrt(1 - rho**2))
print(f"rho(Tj) = {rho:.6f}   w optimo = {w_opt:.6f}")

for w in [0.8, 0.9, 1.0, w_opt, 1.1, 1.2, 1.4, 1.6, 1.8]:
    x, k = sor(A, b, w)
    print(f"w = {w:.4f}  iteraciones = {k:3d}  x = {np.round(x, 6)}")
