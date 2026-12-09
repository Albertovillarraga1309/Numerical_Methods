"""Unidad 6 · Efecto del tamaño de paso en el método de Euler (orden 1).

Chapra y Canale (2015), ejemplo 25.3 (h = 0.25) y figura 25.5 (error en x = 5 contra h).
Genera img/euler-tamano-paso.png.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from euler import euler, f, y_exacta


def errores(h, xf=4.0):
    """Promedios de |error global| y |error local| relativos (%) en los nodos x > 0."""
    x, y = euler(f, 0.0, 1.0, xf, h)
    yv = y_exacta(x)
    y_loc = yv[:-1] + f(x[:-1], yv[:-1]) * h
    eg = np.abs((yv[1:] - y[1:]) / yv[1:]) * 100
    el = np.abs((yv[1:] - y_loc) / yv[1:]) * 100
    return eg.mean(), el.mean()


print("Promedio de |e| en (0, 4]:")
for h in [0.5, 0.25]:
    g, l = errores(h)
    print(f"  h = {h:5.2f}:  global {g:5.1f} %   local {l:5.1f} %")

print("\nError global en x = 5 (y verdadero = -19):")
print("    h      pasos   y Euler      |e| (%)   cociente")
anterior = None
for h in [1, 0.5, 0.1, 0.05, 0.01, 0.005, 0.001]:
    x, y = euler(f, 0.0, 1.0, 5.0, h)
    e = abs((y_exacta(5.0) - y[-1]) / y_exacta(5.0)) * 100
    cociente = "" if anterior is None else f"{anterior / e:8.2f}"
    print(f"{h:7.3f}  {len(x) - 1:6d}  {y[-1]:9.4f}  {e:10.4f}   {cociente}")
    anterior = e

# Figura: soluciones con h = 0.5 y 0.25
xx = np.linspace(0, 4, 300)
fig, eje = plt.subplots(figsize=(6.4, 3.6))
eje.plot(xx, y_exacta(xx), "k", lw=2, label="Solución verdadera")
for h, m in [(0.5, "o--"), (0.25, "s--")]:
    x, y = euler(f, 0.0, 1.0, 4.0, h)
    eje.plot(x, y, m, ms=4, lw=1, label=f"Euler, h = {h}")
eje.set_xlabel("$x$")
eje.set_ylabel("$y$")
eje.grid(alpha=0.3)
eje.legend(fontsize=8)
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "euler-tamano-paso.png"
fig.savefig(salida, dpi=200)
print("\nFigura guardada en", salida)
