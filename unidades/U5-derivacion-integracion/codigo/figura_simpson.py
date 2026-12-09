"""Unidad 5 · Figura: Simpson 1/3 (n = 2 y n = 4) y Simpson 3/8 (n = 3) para f(x) de Chapra.

Genera img/simpson.png. Cada parábola (o cúbica) es el polinomio interpolante que se integra.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from trapecio import f
from simpson import simpson

xx = np.linspace(0, 0.8, 300)
fig, ejes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for eje, (n, grado, titulo) in zip(ejes, [(2, 2, "Simpson 1/3, n = 2"),
                                          (4, 2, "Simpson 1/3, n = 4"),
                                          (3, 3, "Simpson 3/8, n = 3")]):
    x = np.linspace(0, 0.8, n + 1)
    for k in range(0, n, grado):                       # un polinomio por grupo de segmentos
        xs = x[k:k + grado + 1]
        p = np.polyfit(xs, f(xs), grado)
        xp = np.linspace(xs[0], xs[-1], 100)
        eje.fill_between(xp, np.polyval(p, xp), color="tab:orange", alpha=0.35)
        eje.plot(xp, np.polyval(p, xp), "--", color="tab:red", lw=1)
    eje.plot(xx, f(xx), color="tab:blue", lw=2)
    eje.plot(x, f(x), "o", color="tab:red")
    eje.set_title(f"{titulo}:  I = {simpson(f, 0, 0.8, n):.4f}", fontsize=10)
    eje.set_xlabel("$x$")
    eje.grid(alpha=0.3)
ejes[0].set_ylabel("$f(x)$")
fig.suptitle("Valor exacto: 1.640533", fontsize=10)
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "simpson.png"
fig.savefig(salida, dpi=200)
print("Figura guardada en", salida)
