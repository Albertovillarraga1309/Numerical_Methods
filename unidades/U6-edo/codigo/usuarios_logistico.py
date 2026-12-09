"""Unidad 6 · Crecimiento de usuarios de una aplicación con el modelo logístico (ejemplo propio).

dN/dt = r N (1 - N/K),  N(0) = N0.  Solución exacta: N = K / (1 + (K/N0 - 1) e^{-r t}).
Genera img/usuarios-logistico.png.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from euler import euler
from heun_punto_medio import heun, punto_medio

r, K, N0 = 0.5, 10000.0, 100.0        # 1/día, usuarios, usuarios


def f(t, N):
    return r * N * (1 - N / K)


def exacta(t):
    return K / (1 + (K / N0 - 1) * np.exp(-r * t))


h, tf = 2.0, 20.0
print(f"Primer paso con h = {h} días:")
k1 = f(0, N0)
print(f"  k1 = f(0, 100) = {k1:.2f} usuarios/día;  Euler: N1 = {N0 + k1 * h:.2f}")
k2 = f(h, N0 + k1 * h)
print(f"  k2 = f(2, {N0 + k1 * h:.0f}) = {k2:.4f};  Heun: N1 = {N0 + (k1 + k2) / 2 * h:.2f}")
km = f(h / 2, N0 + k1 * h / 2)
print(f"  km = f(1, {N0 + k1 * h / 2:.1f}) = {km:.4f};  Punto medio: N1 = {N0 + km * h:.2f}")
print(f"  Exacta: N(2) = {exacta(2):.2f}")

print("\n  t    exacta     Euler      Heun   Punto medio")
t, Ne = euler(f, 0, N0, tf, h)
_, Nh = heun(f, 0, N0, tf, h)
_, Nm = punto_medio(f, 0, N0, tf, h)
for i in range(0, len(t), 2):
    print(f"{t[i]:4.0f}  {exacta(t[i]):8.1f}  {Ne[i]:8.1f}  {Nh[i]:8.1f}  {Nm[i]:9.1f}")
i10 = int(10 / h)
print(f"\nError en t = 10 días: Euler {exacta(10) - Ne[i10]:.1f}, Heun {exacta(10) - Nh[i10]:.1f},"
      f" punto medio {exacta(10) - Nm[i10]:.1f} usuarios")

tt = np.linspace(0, tf, 300)
fig, eje = plt.subplots(figsize=(6.4, 3.6))
eje.plot(tt, exacta(tt), "k", lw=2, label="Exacta")
for N, nombre, mk in [(Ne, "Euler", "o--"), (Nh, "Heun", "s--"), (Nm, "Punto medio", "^--")]:
    eje.plot(t, N, mk, ms=4, lw=1, label=f"{nombre}, h = {h:.0f} días")
eje.set_xlabel("$t$ (días)")
eje.set_ylabel("Usuarios $N$")
eje.grid(alpha=0.3)
eje.legend(fontsize=8)
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "usuarios-logistico.png"
fig.savefig(salida, dpi=200)
print("Figura guardada en", salida)
