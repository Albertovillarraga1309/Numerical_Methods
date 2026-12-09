"""Unidad 4 · Ajuste de curvas · Regresión lineal por mínimos cuadrados.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos: ejemplos 17.1 y 17.2 de Chapra y Canale (2015).
"""
import numpy as np


def regresion_lineal(x, y):
    """Ajusta y = a0 + a1 x. Devuelve a0, a1, Sr, St, s_y/x y r^2."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    n = len(x)
    sx, sy, sxy, sx2 = np.sum(x), np.sum(y), np.sum(x * y), np.sum(x**2)
    a1 = (n * sxy - sx * sy) / (n * sx2 - sx**2)  # pendiente
    a0 = sy / n - a1 * sx / n           # a0 = media(y) - a1 media(x)
    e = y - (a0 + a1 * x)               # residuos
    Sr = np.sum(e**2)                   # suma de cuadrados de residuos
    St = np.sum((y - sy / n) ** 2)      # suma total respecto a la media
    syx = np.sqrt(Sr / (n - 2))         # error estándar del estimado
    r2 = (St - Sr) / St                 # coeficiente de determinación
    return a0, a1, Sr, St, syx, r2


if __name__ == "__main__":
    x = np.array([1, 2, 3, 4, 5, 6, 7], float)
    y = np.array([0.5, 2.5, 2.0, 4.0, 3.5, 6.0, 5.5])
    n = len(x)
    print(f"Σx = {x.sum():g}, Σy = {y.sum():g}, Σx² = {(x**2).sum():g}, Σxy = {(x*y).sum():g}")
    a0, a1, Sr, St, syx, r2 = regresion_lineal(x, y)
    print(f"a1 = {a1:.7f}   a0 = {a0:.8f}")
    print(f"S_t = {St:.4f}   S_r = {Sr:.4f}")
    print(f"s_y = {np.sqrt(St/(n-1)):.4f}   s_y/x = {syx:.4f}")
    print(f"r² = {r2:.4f}   r = {np.sqrt(r2):.4f}")
    print(f"np.polyfit(x, y, 1) = {np.polyfit(x, y, 1)}  (orden: a1, a0)")

    import matplotlib.pyplot as plt
    xx = np.linspace(0, 8, 50)
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.plot(x, y, "o", label="datos")
    ax.plot(xx, a0 + a1 * xx, "-", label=f"$y = {a0:.4f} + {a1:.4f}x$")
    for xi, yi in zip(x, y):                       # residuos como segmentos verticales
        ax.plot([xi, xi], [yi, a0 + a1 * xi], "r:", lw=1)
    ax.set_xlabel("$x$"); ax.set_ylabel("$y$"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    fig.savefig("../img/regresion-lineal.png", dpi=200)
