# Estabilidad del método explícito para la ecuación de onda: condición CFL
# (Sauer, ejemplo 8.6 y figuras 8.10 y 8.11)
import numpy as np


def onda(c, h, k, T):
    """u_tt = c^2 u_xx, u(x,0) = sin(pi x), u_t = 0, extremos en cero."""
    m = round(1 / h); N = round(T / k); s = c * k / h
    x = np.linspace(0, 1, m + 1)
    w_ant = np.sin(np.pi * x)
    w = w_ant.copy()
    w[1:-1] = (1 - s**2) * w_ant[1:-1] + s**2 / 2 * (w_ant[:-2] + w_ant[2:])
    maximos = []
    for j in range(1, N):
        w_sig = np.zeros_like(w)
        w_sig[1:-1] = ((2 - 2 * s**2) * w[1:-1]
                       + s**2 * (w[:-2] + w[2:]) - w_ant[1:-1])
        w_ant, w = w, w_sig
        maximos.append(np.abs(w).max())
    return s, maximos


for c, k in [(2, 0.025), (2, 0.032), (6, 0.008)]:
    s, maximos = onda(c, 0.05, k, 1.0)
    print(f"c = {c}, h = 0.05, k = {k}: CFL = {s:.2f}")
    for n in (5, 10, 20, len(maximos)):
        n = min(n, len(maximos))
        print(f"   paso {n + 1:3d} (t = {(n + 1) * k:.3f}): max|w| = "
              f"{maximos[n - 1]:.3e}")
