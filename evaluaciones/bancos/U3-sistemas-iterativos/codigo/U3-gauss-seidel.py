# Gauss-Seidel con relajación (Chapra, fig. 11.6)
# Parada: error relativo porcentual máximo menor que es.
import numpy as np


def gauss_seidel(A, b, x0=None, es=1e-5, lam=1.0, imax=100):
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)
    n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, dtype=float)
    for it in range(1, imax + 1):
        ea = 0.0
        for i in range(n):
            viejo = x[i]
            s = b[i] - A[i, :i] @ x[:i] - A[i, i + 1:] @ x[i + 1:]
            x[i] = lam * s / A[i, i] + (1 - lam) * viejo
            if x[i] != 0:
                ea = max(ea, abs((x[i] - viejo) / x[i]) * 100)
        print(f"{it:3d}", np.round(x, 6), f"ea = {ea:.2e} %")
        if ea < es:
            return x, it
    print("No convergió en", imax, "iteraciones")
    return x, imax


# Ejemplo 11.3 de Chapra
A = [[3, -0.1, -0.2], [0.1, 7, -0.3], [0.3, -0.2, 10]]
b = [7.85, -19.3, 71.4]
x, it = gauss_seidel(A, b, es=1e-5)
print("x =", x, "en", it, "iteraciones")
