# SOR con el factor de relajación óptimo para la ecuación de Poisson
# (Burden y Faires, ejercicios 5 y 6 del conjunto 12.1)
import numpy as np


def poisson_sor(a, b, c, d, n, m, f, g, w_rel=1.0, tol=1e-6, N=5000):
    """Algoritmo 12.1 con sobrerrelajación: w_nuevo = (1-w)w_viejo + w z."""
    h, k = (b - a) / n, (d - c) / m
    x, y = a + h * np.arange(n + 1), c + k * np.arange(m + 1)
    lam = (h / k) ** 2
    w = np.zeros((n + 1, m + 1))
    w[:, 0], w[:, m] = g(x, y[0]), g(x, y[m])
    w[0, :], w[n, :] = g(x[0], y), g(x[n], y)
    F = f(x[:, None], y[None, :])
    for it in range(1, N + 1):
        norma = 0.0
        for j in range(m - 1, 0, -1):
            for i in range(1, n):
                z = (-h**2 * F[i, j] + w[i + 1, j] + w[i - 1, j]
                     + lam * (w[i, j + 1] + w[i, j - 1])) / (2 * (1 + lam))
                nuevo = (1 - w_rel) * w[i, j] + w_rel * z
                norma = max(norma, abs(nuevo - w[i, j]))
                w[i, j] = nuevo
        if norma <= tol:
            return w, it
    raise RuntimeError("no convergió")


def omega_optimo(n, m, h, k):
    """Radio espectral de Jacobi (cinco puntos) y omega óptimo (teor. 7.26)."""
    lam = (h / k) ** 2
    rho = (np.cos(np.pi / n) + lam * np.cos(np.pi / m)) / (1 + lam)
    return rho, 2 / (1 + np.sqrt(1 - rho**2))


casos = {
    "a": (0, 1, 0, 1, 5, 5, lambda x, y: 0 * x * y, lambda x, y: x * y),
    "b": (0, np.pi, 0, np.pi / 2, 5, 5, lambda x, y: -(np.cos(x + y) + np.cos(x - y)),
          lambda x, y: np.cos(x) * np.cos(y)),
    "c": (0, 2, 0, 1, 10, 10, lambda x, y: (x * x + y * y) * np.exp(x * y),
          lambda x, y: np.exp(x * y)),
    "d": (1, 2, 1, 2, 10, 10, lambda x, y: x / y + y / x,
          lambda x, y: x * y * np.log(x * y)),
}
print("caso  rho_J    omega   iter. GS  iter. SOR")
for nombre, (a, b, c, d, n, m, f, g) in casos.items():
    rho, w_opt = omega_optimo(n, m, (b - a) / n, (d - c) / m)
    _, it_gs = poisson_sor(a, b, c, d, n, m, f, g, 1.0)
    _, it_sor = poisson_sor(a, b, c, d, n, m, f, g, w_opt)
    print(f"  {nombre}   {rho:.4f}  {w_opt:.4f}  {it_gs:6d}  {it_sor:8d}")

# Comprobación de que el omega de la fórmula es (casi) el mejor, en el caso c
a, b, c, d, n, m, f, g = casos["c"]
print("\nCaso c: iteraciones según omega")
for w_rel in (1.2, 1.4, 1.5, 1.56, 1.6, 1.7, 1.8):
    it = poisson_sor(a, b, c, d, n, m, f, g, w_rel)[1]
    print(f"  omega = {w_rel:.2f}: {it} iteraciones")
