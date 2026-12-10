# Sistema de 80 ecuaciones (Burden, ej. 15 del conjunto 7.3)
import numpy as np

n = 80
A = np.zeros((n, n))
for i in range(1, n + 1):          # i, j empiezan en 1 como en el libro
    for j in range(1, n + 1):
        if j == i:
            A[i - 1, j - 1] = 2 * i
        elif abs(j - i) == 2:
            A[i - 1, j - 1] = 0.5 * i
        elif abs(j - i) == 4:
            A[i - 1, j - 1] = 0.25 * i
b = np.full(n, np.pi)


def iterar(A, b, metodo, tol=1e-5, nmax=1000):
    d = np.diag(A)
    x = np.zeros(len(b))
    for k in range(1, nmax + 1):
        viejo = x.copy()
        if metodo == "jacobi":
            x = (b - (A @ viejo - d * viejo)) / d
        else:                                   # Gauss-Seidel
            for i in range(len(b)):
                s = b[i] - A[i, :i] @ x[:i] - A[i, i + 1:] @ x[i + 1:]
                x[i] = s / d[i]
        if np.max(np.abs(x - viejo)) < tol:
            return x, k
    return x, nmax


# ¿Es diagonalmente dominante?
fuera = np.abs(A).sum(axis=1) - np.abs(np.diag(A))
print("diagonal dominante:", np.all(np.abs(np.diag(A)) > fuera))
xs = np.linalg.solve(A, b)
for m in ["jacobi", "gauss-seidel"]:
    x, k = iterar(A, b, m)
    err = np.max(np.abs(x - xs))
    print(f"{m:13s} k = {k:3d}  x1 = {x[0]:.6f}  x80 = {x[-1]:.6f}"
          f"  error = {err:.1e}")
