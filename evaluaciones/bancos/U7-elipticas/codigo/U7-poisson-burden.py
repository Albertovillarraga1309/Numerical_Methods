# Algoritmo 12.1 de Burden y Faires (diferencias finitas para la ecuación de Poisson,
# resuelta con Gauss-Seidel). Ejercicio 3 del conjunto 12.1.
import numpy as np


def poisson_gs(a, b, c, d, n, m, f, g, tol=1e-6, N=1000):
    """Resuelve u_xx + u_yy = f en [a,b]x[c,d] con u = g en el borde.
    n subintervalos en x, m en y. Gauss-Seidel recorriendo las filas de
    arriba hacia abajo; para cuando el mayor cambio entre iteraciones
    es <= tol."""
    h, k = (b - a) / n, (d - c) / m
    x = a + h * np.arange(n + 1)
    y = c + k * np.arange(m + 1)
    lam = (h / k) ** 2
    mu = 2 * (1 + lam)
    w = np.zeros((n + 1, m + 1))
    for i in range(n + 1):
        w[i, 0], w[i, m] = g(x[i], y[0]), g(x[i], y[m])
    for j in range(m + 1):
        w[0, j], w[n, j] = g(x[0], y[j]), g(x[n], y[j])
    for it in range(1, N + 1):
        norma = 0.0
        for j in range(m - 1, 0, -1):
            for i in range(1, n):
                z = (-h**2 * f(x[i], y[j]) + w[i + 1, j] + w[i - 1, j]
                     + lam * (w[i, j + 1] + w[i, j - 1])) / mu
                norma = max(norma, abs(z - w[i, j]))
                w[i, j] = z
        if norma <= tol:
            return x, y, w, it
    raise RuntimeError("se excedió el número máximo de iteraciones")


casos = {
    "a": (0, 1, 0, 1, 5, 5, lambda x, y: 0.0, lambda x, y: x * y, [(2, 2), (4, 4)]),
    "b": (0, np.pi, 0, np.pi / 2, 5, 5, lambda x, y: -(np.cos(x + y) + np.cos(x - y)),
          lambda x, y: np.cos(x) * np.cos(y), [(2, 1), (4, 3)]),
    "c": (0, 2, 0, 1, 10, 10, lambda x, y: (x * x + y * y) * np.exp(x * y),
          lambda x, y: np.exp(x * y), [(4, 3), (8, 7)]),
    "d": (1, 2, 1, 2, 10, 10, lambda x, y: x / y + y / x,
          lambda x, y: x * y * np.log(x * y), [(2, 2), (8, 8)]),
}
for nombre, (a, b, c, d, n, m, f, g, puntos) in casos.items():
    x, y, w, it = poisson_gs(a, b, c, d, n, m, f, g)
    print(f"{nombre}) {it} iteraciones")
    for i, j in puntos:
        u = g(x[i], y[j])
        print(f"  ({x[i]:.4f}, {y[j]:.4f})  w = {w[i, j]:.7f}  u = {u:.7f}"
              f"  |u-w| = {abs(u - w[i, j]):.1e}")
