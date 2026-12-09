"""Unidad 4 · Splines · Función de Runge con splines e interpolación bilineal.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Runge: ejemplo propio (compárese con runge.py). Bilineal: ejemplo 18.11 de Chapra y Canale (2015).
"""
import numpy as np
from scipy.interpolate import CubicSpline


def f(x):
    return 1 / (1 + 25 * x**2)


xx = np.linspace(-1, 1, 1001)
print("puntos   error máx. spline lineal   error máx. spline cúbico")
for n in (4, 8, 12, 16, 20):
    xe = np.linspace(-1, 1, n + 1)               # n + 1 puntos equiespaciados
    el = max(abs(f(xx) - np.interp(xx, xe, f(xe))))
    ec = max(abs(f(xx) - CubicSpline(xe, f(xe), bc_type="natural")(xx)))
    print(f"{n + 1:6d}   {el:24.4f}   {ec:24.4f}")


def bilineal(x1, x2, y1, y2, f11, f21, f12, f22, xi, yi):
    """Ecuación (18.41): f11 = f(x1, y1), f21 = f(x2, y1), f12 = f(x1, y2), f22 = f(x2, y2)."""
    fy1 = (xi - x2) / (x1 - x2) * f11 + (xi - x1) / (x2 - x1) * f21   # (18.38)
    fy2 = (xi - x2) / (x1 - x2) * f12 + (xi - x1) / (x2 - x1) * f22   # (18.39)
    return (yi - y2) / (y1 - y2) * fy1 + (yi - y1) / (y2 - y1) * fy2  # (18.40)


# Ejemplo 18.11: T(2,1) = 60, T(9,1) = 57.5, T(2,6) = 55, T(9,6) = 70; estimar T(5.25, 4.8)
print("T(5.25, 4.8) =", round(bilineal(2, 9, 1, 6, 60, 57.5, 55, 70, 5.25, 4.8), 4))

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    from lagrange import lagrange
    xe = np.linspace(-1, 1, 11)
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    ax.plot(xx, f(xx), "k-", lw=2, label="$f(x)$")
    ax.plot(xx, [lagrange(xe, f(xe), t) for t in xx], "--", label="polinomio grado 10")
    ax.plot(xx, CubicSpline(xe, f(xe), bc_type="natural")(xx), label="spline cúbico")
    ax.plot(xe, f(xe), "o", color="C3")
    ax.set_ylim(-0.5, 2.0); ax.set_xlabel("$x$"); ax.grid(alpha=0.3); ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig("../img/splines-runge.png", dpi=200)
