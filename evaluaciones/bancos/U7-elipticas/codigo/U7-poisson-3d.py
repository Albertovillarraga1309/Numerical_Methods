# Ecuación de Poisson en un cubo unitario (Chapra, problema 29.19)
#   T_xx + T_yy + T_zz = f = -10,  T = 0 en las seis caras,  dx = dy = dz = 1/6
import numpy as np


def poisson_cubo(n, f):
    """Cubo unitario con n subintervalos por lado: (n-1)^3 incógnitas.
    Ecuación de siete puntos: suma de los 6 vecinos - 6 T = h^2 f."""
    h = 1 / n
    m = n - 1
    N = m**3
    idx = lambda i, j, k: (i - 1) + m * (j - 1) + m * m * (k - 1)
    A = np.zeros((N, N))
    b = np.full(N, h * h * f)
    for k in range(1, n):
        for j in range(1, n):
            for i in range(1, n):
                p = idx(i, j, k)
                A[p, p] = -6
                for (a, bb, c) in [(i + 1, j, k), (i - 1, j, k), (i, j + 1, k),
                                   (i, j - 1, k), (i, j, k + 1), (i, j, k - 1)]:
                    if 1 <= a <= m and 1 <= bb <= m and 1 <= c <= m:
                        A[p, idx(a, bb, c)] = 1   # en las caras T = 0
    T = np.linalg.solve(A, b).reshape(m, m, m)      # T[k-1, j-1, i-1]
    return T


T = poisson_cubo(6, -10)
print(f"h = 1/6: {T.size} incógnitas; T máxima (centro) = {T[2, 2, 2]:.5f}")
print("Plano z = 1/2:")
for j in range(4, -1, -1):
    print("  ".join(f"{T[2, j, i]:.5f}" for i in range(5)))
T12 = poisson_cubo(12, -10)
print(f"h = 1/12: T en el centro = {T12[5, 5, 5]:.5f}")
