"""Unidad 7 · EDP · Comparación de los métodos para la barra caliente (tabla 30.1 de Chapra).

Usa calor_1d.py. Barra de 10 cm, k = 0.835 cm^2/s, extremos a 100 y 50 °C, T inicial = 0.
  1) T(2 cm, 10 s) con dx = 2 cm y distintos dt (tabla 30.1), frente a la solución analítica.
  2) Lo mismo con Crank-Nicolson y dx más pequeños.
  3) Figuras: perfiles con el método explícito estable y la inestabilidad con lambda = 0.735.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from calor_1d import analitica, crank_nicolson, explicito, implicito, resolver

k, L, Ta, Tb = 0.835, 10.0, 100.0, 50.0
exacta = analitica(2.0, 10.0, k, L, Ta, Tb)
print(f"Analítica T(2, 10) = {exacta:.4f}")

print("\n  dt     lambda    Explícito  Implícito  Crank-Nicolson   (dx = 2 cm)")
for dt in [10, 5, 2, 1, 0.5, 0.2]:
    lam = k * dt / 2.0**2
    pasos = int(round(10 / dt))
    r = [resolver(m, np.zeros(4), lam, Ta, Tb, pasos)[0] for m in (explicito, implicito, crank_nicolson)]
    print(f"{dt:5.1f}  {lam:9.6f}  {r[0]:9.2f}  {r[1]:9.2f}  {r[2]:9.2f}")

print("\n  dx     dt     T(2,10) Crank-Nicolson   error")
for dx, dt in [(2.0, 0.2), (1.0, 0.1), (0.5, 0.05), (0.25, 0.025)]:
    m = int(round(L / dx)) - 1                    # nodos interiores
    lam = k * dt / dx**2
    T = resolver(crank_nicolson, np.zeros(m), lam, Ta, Tb, int(round(10 / dt)))
    valor = T[int(round(2.0 / dx)) - 1]
    print(f"{dx:5.2f}  {dt:6.3f}  {valor:12.4f}  {exacta - valor:12.4f}")

# ---------- figuras ----------
carpeta = Path(__file__).resolve().parent.parent / "img"
x = np.arange(0, 10.1, 2.0)
fig, ax = plt.subplots(figsize=(5.2, 3.5))
xf = np.linspace(0, 10, 101)
for t, color in zip([3, 6, 9, 12], ["C0", "C1", "C2", "C3"]):
    T = resolver(explicito, np.zeros(4), 0.020875, Ta, Tb, int(round(t / 0.1)))
    ax.plot(x, np.concatenate(([Ta], T, [Tb])), "o", color=color, label=f"t = {t} s")
    ax.plot(xf, [analitica(xi, t, k, L, Ta, Tb) for xi in xf], "-", color=color, lw=1)
ax.set_xlabel("x (cm)")
ax.set_ylabel("T (°C)")
ax.set_title("Explícito (puntos, Δx = 2 cm) y solución analítica (líneas)", fontsize=9)
ax.legend(fontsize=8)
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(carpeta / "calor-explicito.png", dpi=200)

fig, axs = plt.subplots(1, 3, figsize=(8, 2.6))
dt = 0.735 * 4 / k                                # lambda = 0.735
for ax, pasos in zip(axs, [4, 8, 12]):
    T = resolver(explicito, np.zeros(4), 0.735, Ta, Tb, pasos)
    ax.plot(x, np.concatenate(([Ta], T, [Tb])), "o-", color="C3")
    ax.set_title(f"{pasos} pasos, t = {pasos * dt:.1f} s", fontsize=9)
    ax.set_xlabel("x (cm)")
    ax.grid(alpha=0.3)
axs[0].set_ylabel("T (°C)")
fig.suptitle("Método explícito con λ = 0.735 > 1/2: inestable", fontsize=10)
fig.tight_layout()
fig.savefig(carpeta / "calor-inestable.png", dpi=200)
print("Figuras guardadas en", carpeta)
