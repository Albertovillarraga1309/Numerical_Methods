"""Unidad 2 · Raíces de ecuaciones · Método gráfico.

Tabula f(c) del paracaidista (Chapra y Canale, ejemplo 5.1) y guarda la
figura img/metodo-grafico.png con f(c) y con f(x) = sin(10x) + cos(3x).
"""
import math
import os

import matplotlib
matplotlib.use("Agg")                 # permite guardar la figura sin pantalla
import matplotlib.pyplot as plt
import numpy as np


def f(c):
    """Paracaidista: m = 68.1 kg, v = 40 m/s en t = 10 s, g = 9.81 m/s^2."""
    return 668.06 / c * (1 - math.exp(-0.146843 * c)) - 40


print("   c      f(c)")
for c in range(4, 24, 4):
    print(f"{c:4d}  {f(c):8.3f}")
print(f"f(14.75) = {f(14.75):.4f}")

fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
c = np.linspace(3, 21, 300)
ax[0].plot(c, [f(ci) for ci in c])
ax[0].axhline(0, color="k", lw=0.8)
ax[0].plot(14.75, 0, "o", color="tab:red")
ax[0].set(xlabel="c (kg/s)", ylabel="f(c)", title="Paracaidista: raíz cerca de 14.75")
ax[0].grid(True)
x = np.linspace(0, 5, 2000)
ax[1].plot(x, np.sin(10 * x) + np.cos(3 * x))
ax[1].axhline(0, color="k", lw=0.8)
ax[1].set(xlabel="x", ylabel="f(x)", title="sin(10x) + cos(3x) en [0, 5]")
ax[1].grid(True)
fig.tight_layout()
ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "img", "metodo-grafico.png")
fig.savefig(ruta, dpi=150)
print("Figura guardada en img/metodo-grafico.png")
