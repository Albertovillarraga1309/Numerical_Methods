"""Unidad 3 · Sistemas lineales · Condición de la matriz de Hilbert y cifras perdidas.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo propio: se resuelve [H]{x} = {b} con solución exacta conocida (todos unos).
"""
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import hilbert


def experimento(n):
    """Resuelve H x = H*unos en doble precisión y devuelve (Cond_inf, error relativo, residuo)."""
    H = hilbert(n)
    x_exacta = np.ones(n)
    b = H @ x_exacta
    x = np.linalg.solve(H, b)                       # LU con pivoteo parcial
    cond = np.linalg.cond(H, np.inf)
    error = np.max(np.abs(x - x_exacta)) / np.max(np.abs(x_exacta))
    residuo = np.max(np.abs(b - H @ x)) / np.max(np.abs(b))
    return cond, error, residuo


if __name__ == "__main__":
    t = -np.log10(np.finfo(float).eps)              # cifras de la doble precisión (~15.65)
    print(f"Doble precisión: eps = {np.finfo(float).eps:.2e}, t = {t:.2f} cifras")
    print(" n    Cond_inf     error rel.   residuo rel.  cifras correctas  t - log10(Cond)")
    ns, conds, errores = range(2, 13), [], []
    for n in ns:
        cond, err, res = experimento(n)
        conds.append(cond)
        errores.append(err)
        cifras = -np.log10(err) if err > 0 else np.inf
        print(f"{n:2d}  {cond:10.3e}   {err:10.2e}   {res:10.2e}   {cifras:10.1f}"
              f"        {t - np.log10(cond):6.1f}")
    fig, ax = plt.subplots(figsize=(7, 3.6))
    ax.semilogy(ns, conds, "o-", label=r"Cond$_\infty[H]$")
    ax.semilogy(ns, errores, "s-", label="error relativo de {x}")
    ax.semilogy(ns, np.array(conds) * np.finfo(float).eps, "k--", label=r"Cond $\times$ eps")
    ax.set_xlabel("n")
    ax.legend()
    ax.grid(True, which="major", alpha=0.4)
    fig.tight_layout()
    fig.savefig("../img/hilbert-condicion.png", dpi=200)
