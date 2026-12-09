"""Unidad 5 · Figura: trapecio simple y de aplicación múltiple para f(x) de Chapra (ej. 21.1 y 21.2).

Genera img/trapecio-compuesto.png.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from trapecio import f, trapecio_compuesto

xx = np.linspace(0, 0.8, 300)
fig, ejes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
for eje, n in zip(ejes, [1, 2, 4]):
    x = np.linspace(0, 0.8, n + 1)
    eje.fill_between(x, f(x), color="tab:orange", alpha=0.35, label="trapecios")
    eje.plot(x, f(x), "o--", color="tab:red", lw=1)
    eje.plot(xx, f(xx), color="tab:blue", lw=2, label="$f(x)$")
    I = trapecio_compuesto(f, 0, 0.8, n)
    eje.set_title(f"n = {n}:  I = {I:.4f}")
    eje.set_xlabel("$x$")
    eje.grid(alpha=0.3)
ejes[0].set_ylabel("$f(x)$")
ejes[0].legend(loc="upper left", fontsize=8)
fig.suptitle("Valor exacto: 1.640533", fontsize=10)
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "trapecio-compuesto.png"
fig.savefig(salida, dpi=200)
print("Figura guardada en", salida)
