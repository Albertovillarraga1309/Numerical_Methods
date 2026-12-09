"""Unidad 4 · Interpolación · Polinomio de interpolación de Lagrange.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos: ejemplos 18.6 y 18.7 de Chapra y Canale (2015).
"""
import numpy as np


def lagrange(x, y, xx):
    """f_n(xx) = suma de L_i(xx) f(x_i); L_i = prod (xx - x_j)/(x_i - x_j) (fig. 18.11)."""
    n = len(x)
    suma = 0.0
    for i in range(n):
        producto = y[i]
        for j in range(n):
            if j != i:
                producto *= (xx - x[j]) / (x[i] - x[j])
        suma += producto
    return suma


if __name__ == "__main__":
    # Ejemplo 18.6: ln 2 con los puntos 1, 4, 6
    x = [1, 4, 6]
    y = [0, 1.386294, 1.791760]
    print(f"f1(2) = {lagrange(x[:2], y[:2], 2):.6f}")
    print(f"f2(2) = {lagrange(x, y, 2):.6f}")

    # Ejemplo 18.7: velocidad del paracaidista en t = 10 s (cm/s)
    t = np.array([1, 3, 5, 7, 13], float)
    v = np.array([800, 2310, 3090, 3940, 4755], float)
    puntos = {4: [0, 1, 2, 3, 4], 3: [1, 2, 3, 4], 2: [2, 3, 4], 1: [3, 4]}
    for g, idx in puntos.items():
        print(f"grado {g} (t = {t[idx].astype(int).tolist()}): v(10) = {lagrange(t[idx], v[idx], 10):7.1f} cm/s")

    import matplotlib.pyplot as plt
    tt = np.linspace(0, 15, 300)
    fig, axs = plt.subplots(2, 2, figsize=(7, 4.2), sharex=True, sharey=True)
    for ax, (g, idx) in zip(axs.flat, puntos.items()):
        ax.plot(tt, [lagrange(t[idx], v[idx], ti) for ti in tt], "-")
        ax.plot(t, v, "ko", ms=4)
        ax.plot(10, lagrange(t[idx], v[idx], 10), "rs", ms=5)
        ax.set_title(f"grado {g}", fontsize=9); ax.set_ylim(0, 7000); ax.grid(alpha=0.3)
    for ax in axs[1]:
        ax.set_xlabel("t (s)")
    for ax in axs[:, 0]:
        ax.set_ylabel("v (cm/s)")
    fig.tight_layout()
    fig.savefig("../img/lagrange-paracaidista.png", dpi=200)
