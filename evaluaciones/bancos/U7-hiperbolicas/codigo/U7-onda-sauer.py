# Ecuación de onda u_tt = c^2 u_xx con fronteras no nulas
# (Sauer, sección 8.2, problema de computadora 1; ejercicio 1)
import numpy as np


def onda(c, f, g, izq, der, a, b, T, h, k):
    """Método explícito (Sauer, ecs. 8.30 y 8.32) en [a, b] x [0, T]."""
    m = round((b - a) / h)
    N = round(T / k)
    s = c * k / h                              # número CFL
    x = np.linspace(a, b, m + 1)
    w = np.zeros((N + 1, m + 1))
    w[0] = f(x)
    w[:, 0] = izq(k * np.arange(N + 1))        # u(a, t)
    w[:, -1] = der(k * np.arange(N + 1))       # u(b, t)
    w[0, 0], w[0, -1] = izq(0), der(0)
    w[1, 1:-1] = ((1 - s**2) * w[0, 1:-1] + k * g(x[1:-1])
                  + s**2 / 2 * (w[0, :-2] + w[0, 2:]))
    for j in range(1, N):
        w[j + 1, 1:-1] = ((2 - 2 * s**2) * w[j, 1:-1]
                          + s**2 * (w[j, :-2] + w[j, 2:]) - w[j - 1, 1:-1])
    return x, w, s


pi = np.pi
problemas = {
    "(a)": (4, lambda x: np.sin(pi * x), lambda x: 0 * x,
            lambda t: 0 * t, lambda t: 0 * t,
            lambda x, t: np.sin(pi * x) * np.cos(4 * pi * t)),
    "(b)": (2, lambda x: np.exp(-x), lambda x: -2 * np.exp(-x),
            lambda t: np.exp(-2 * t), lambda t: np.exp(-1 - 2 * t),
            lambda x, t: np.exp(-x - 2 * t)),
    "(c)": (1, lambda x: np.log(1 + x), lambda x: 1 / (1 + x),
            lambda t: np.log(1 + t), lambda t: np.log(2 + t),
            lambda x, t: np.log(1 + x + t)),
}
h = 0.05
for nombre, (c, f, g, izq, der, u) in problemas.items():
    x, w, s = onda(c, f, g, izq, der, 0, 1, 1, h, h / c)
    t = np.linspace(0, 1, w.shape[0])
    err = np.abs(w - u(x[None, :], t[:, None])).max()
    print(f"{nombre} c = {c}, k = {h / c:.4f}, CFL = {s:.2f}: "
          f"error máximo en la malla = {err:.2e}")
