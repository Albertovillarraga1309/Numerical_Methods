"""Unidad 6 · Sistema masa-resorte amortiguado (EDO de 2.º orden) con Euler y RK4 (ejemplo propio).

m x'' + c x' + k x = 0  ->  sistema:  x' = v,  v' = -(c v + k x)/m   (Chapra, ecs. PT7.2 a PT7.6).
Genera img/masa-resorte.png.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from runge_kutta import rk4
from sistemas_edo import euler_sistema

m, c, k = 2.0, 1.2, 50.0          # kg, N s/m, N/m
x0, v0 = 0.1, 0.0                  # m, m/s
wn = np.sqrt(k / m)                # frecuencia natural (rad/s)
zeta = c / (2 * np.sqrt(k * m))    # razón de amortiguamiento
wd = wn * np.sqrt(1 - zeta**2)     # frecuencia amortiguada


def f(t, y):
    x, v = y
    return np.array([v, -(c * v + k * x) / m])


def exacta(t):
    return np.exp(-zeta * wn * t) * (x0 * np.cos(wd * t) + zeta * wn * x0 / wd * np.sin(wd * t))


def energia(x, v):
    return 0.5 * m * v**2 + 0.5 * k * x**2


print(f"wn = {wn:.4f} rad/s, zeta = {zeta:.4f}, wd = {wd:.4f} rad/s, periodo = {2 * np.pi / wd:.4f} s")
h, tf = 0.05, 10.0
y0 = np.array([x0, v0])
print("Primer paso de RK4 (h = 0.05 s):")
k1 = f(0, y0); k2 = f(h / 2, y0 + k1 * h / 2); k3 = f(h / 2, y0 + k2 * h / 2); k4 = f(h, y0 + k3 * h)
for nombre, kk in [("k1", k1), ("k2", k2), ("k3", k3), ("k4", k4)]:
    print(f"  {nombre} = [{kk[0]:9.5f}, {kk[1]:9.5f}]")
y1 = y0 + (k1 + 2 * k2 + 2 * k3 + k4) / 6 * h
print(f"  x(0.05) = {y1[0]:.6f} m, v(0.05) = {y1[1]:.6f} m/s;  exacta x = {exacta(h):.6f} m")

t, ye = euler_sistema(f, 0, y0, tf, h)
_, yr = rk4(f, 0, y0, tf, h)
print("\n   t      exacta      Euler        RK4")
for ti in [1, 2, 5, 10]:
    i = int(round(ti / h))
    print(f"{t[i]:5.1f}  {exacta(t[i]):9.5f}  {ye[i, 0]:9.5f}  {yr[i, 0]:9.5f}")
E0 = energia(x0, v0)
print(f"\nEnergía inicial: {E0:.4f} J")
i = len(t) - 1
print(f"Energía en t = 10 s: Euler {energia(*ye[i]):.4f} J;  RK4 {energia(*yr[i]):.6f} J")
print(f"Máximo error de RK4 en [0, 10]: {np.max(abs(yr[:, 0] - exacta(t))):.2e} m")

fig, eje = plt.subplots(figsize=(6.4, 3.6))
tt = np.linspace(0, tf, 2000)
eje.plot(tt, exacta(tt), "k", lw=2, label="Exacta")
eje.plot(t, ye[:, 0], "--", color="tab:red", lw=1, label="Euler, h = 0.05 s")
eje.plot(t[::4], yr[::4, 0], "o", ms=3, color="tab:blue", label="RK4, h = 0.05 s")
eje.set_xlabel("$t$ (s)")
eje.set_ylabel("$x$ (m)")
eje.grid(alpha=0.3)
eje.legend(fontsize=8, loc="upper right")
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "masa-resorte.png"
fig.savefig(salida, dpi=200)
print("Figura guardada en", salida)
