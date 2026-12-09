"""Unidad 4 · Splines · Trazador cúbico natural (segundas derivadas nulas en los extremos).

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos: tabla 18.1 y ejemplo 18.10 de Chapra y Canale (2015).
"""
import numpy as np


def spline_natural(x, y):
    """Segundas derivadas d2[0..n] en los nodos: sistema tridiagonal (18.37), d2[0] = d2[n] = 0."""
    n = len(x) - 1
    h = np.diff(x)                                   # h_i = x_i+1 - x_i
    e = h[:-1].copy(); f = 2 * (h[:-1] + h[1:]); g = h[1:].copy()   # subdiag., diag., superdiag.
    r = 6 / h[1:] * (y[2:] - y[1:-1]) + 6 / h[:-1] * (y[:-2] - y[1:-1])
    for k in range(1, n - 1):                        # Thomas (Unidad 3): eliminación
        factor = e[k] / f[k - 1]
        f[k] -= factor * g[k - 1]; r[k] -= factor * r[k - 1]
    d2 = np.zeros(n + 1)
    d2[n - 1] = r[-1] / f[-1]                        # sustitución hacia atrás
    for k in range(n - 3, -1, -1):
        d2[k + 1] = (r[k] - g[k] * d2[k + 2]) / f[k]
    return d2


def evaluar_spline(x, y, d2, xx):
    """Ecuación (18.36) en el intervalo [x_i-1, x_i] que contiene xx."""
    i = min(max(np.searchsorted(x, xx), 1), len(x) - 1)
    h = x[i] - x[i - 1]
    return (d2[i - 1] / (6 * h) * (x[i] - xx)**3 + d2[i] / (6 * h) * (xx - x[i - 1])**3
            + (y[i - 1] / h - d2[i - 1] * h / 6) * (x[i] - xx)
            + (y[i] / h - d2[i] * h / 6) * (xx - x[i - 1]))


if __name__ == "__main__":
    x = np.array([3.0, 4.5, 7.0, 9.0])
    y = np.array([2.5, 1.0, 2.5, 0.5])
    d2 = spline_natural(x, y)
    print("f''(4.5) =", round(d2[1], 5), "  f''(7) =", round(d2[2], 5))
    print(f"f2(5) = {evaluar_spline(x, y, d2, 5.0):.6f}")
    # Comprobación con SciPy (bc_type="natural": misma condición de extremos)
    from scipy.interpolate import CubicSpline
    s = CubicSpline(x, y, bc_type="natural")
    print(f"SciPy natural: s(5) = {float(s(5.0)):.6f}",
          f"  por defecto (not-a-knot): {float(CubicSpline(x, y)(5.0)):.6f}")

    # Figura: lineal, cuadrático, cúbico natural y polinomio cúbico (como la figura 18.16)
    import matplotlib.pyplot as plt
    from splines_lineal_cuadratico import spline_lineal, spline_cuadratico
    from lagrange import lagrange
    xx = np.linspace(3, 9, 400)
    coef = spline_cuadratico(x, y)
    tramo = np.clip(np.searchsorted(x, xx) - 1, 0, 2)
    cuad = coef[tramo, 0] * xx**2 + coef[tramo, 1] * xx + coef[tramo, 2]
    fig, ax = plt.subplots(1, 3, figsize=(8, 2.6), sharey=True)
    ax[0].plot(xx, [spline_lineal(x, y, t) for t in xx]); ax[0].set_title("a) lineal", fontsize=9)
    ax[1].plot(xx, cuad); ax[1].set_title("b) cuadrático", fontsize=9)
    ax[2].plot(xx, [evaluar_spline(x, y, d2, t) for t in xx], label="cúbico natural")
    ax[2].plot(xx, [lagrange(x, y, t) for t in xx], "--", label="polinomio cúbico")
    ax[2].set_title("c) cúbico", fontsize=9); ax[2].legend(fontsize=7)
    for a in ax:
        a.plot(x, y, "ko"); a.set_xlabel("$x$"); a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig("../img/splines-comparacion.png", dpi=200)
