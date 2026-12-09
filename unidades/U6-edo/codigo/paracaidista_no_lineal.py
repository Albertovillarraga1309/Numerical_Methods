"""Unidad 6 · Paracaidista con arrastre lineal y no lineal resuelto con Euler.

Chapra y Canale (2015), ejemplo 25.4 (ecs. E25.4.1 y E25.4.2), h = 0.1 s.
Genera img/paracaidista-no-lineal.png.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from euler import euler

g, m, c = 9.81, 68.1, 12.5          # m/s^2, kg, kg/s
a, b, vmax = 8.3, 2.2, 46.0          # constantes empíricas del modelo no lineal


def lineal(t, v):
    return g - c / m * v


def no_lineal(t, v):
    return g - c / m * (v + a * (v / vmax) ** b)


h, tf = 0.1, 15.0
t, v_lin = euler(lineal, 0.0, 0.0, tf, h)
_, v_nl = euler(no_lineal, 0.0, 0.0, tf, h)
v_exacta = g * m / c * (1 - np.exp(-c / m * t))

print("  t (s)  v lineal Euler  v lineal exacta  v no lineal Euler")
for i in range(0, len(t), 25):
    print(f"{t[i]:6.1f}  {v_lin[i]:14.4f}  {v_exacta[i]:15.4f}  {v_nl[i]:17.4f}")

# Velocidad terminal: la pendiente se anula
vt_lin = g * m / c
vt_nl = vt_lin
for _ in range(50):                  # punto fijo sencillo para v + a (v/vmax)^b = g m / c
    vt_nl = g * m / c - a * (vt_nl / vmax) ** b
print(f"\nVelocidad terminal lineal:    {vt_lin:.4f} m/s")
print(f"Velocidad terminal no lineal: {vt_nl:.4f} m/s")

fig, eje = plt.subplots(figsize=(6.4, 3.6))
eje.plot(t, v_exacta, "k", lw=1, label="Lineal, solución exacta")
eje.plot(t[::10], v_lin[::10], "o", ms=3, label="Lineal, Euler h = 0.1 s")
eje.plot(t, v_nl, "r", lw=2, label="No lineal, Euler h = 0.1 s")
eje.set_xlabel("$t$ (s)")
eje.set_ylabel("$v$ (m/s)")
eje.grid(alpha=0.3)
eje.legend(fontsize=8)
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "paracaidista-no-lineal.png"
fig.savefig(salida, dpi=200)
print("Figura guardada en", salida)
