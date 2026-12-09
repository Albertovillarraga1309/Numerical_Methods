"""Unidad 6 · Respuesta al escalón de un circuito RLC serie con RK4 y con SciPy (ejemplo propio).

L di/dt + R i + v_C = V,  C dv_C/dt = i   ->   sistema de dos EDO de primer orden en (v_C, i).
Genera img/circuito-rlc.png.
"""
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from runge_kutta import rk4

V, R, L, C = 10.0, 10.0, 0.1, 100e-6     # V, ohm, H, F
alfa = R / (2 * L)                         # 1/s
w0 = 1 / np.sqrt(L * C)                    # rad/s
wd = np.sqrt(w0**2 - alfa**2)              # subamortiguado: alfa < w0


def f(t, y):
    vc, i = y
    return np.array([i / C, (V - R * i - vc) / L])


def vc_exacto(t):
    return V * (1 - np.exp(-alfa * t) * (np.cos(wd * t) + alfa / wd * np.sin(wd * t)))


print(f"alfa = {alfa:.1f} 1/s, w0 = {w0:.2f} rad/s, wd = {wd:.2f} rad/s, periodo = {2e3 * np.pi / wd:.3f} ms")
h, tf = 0.5e-3, 0.1
y0 = np.array([0.0, 0.0])
k1 = f(0, y0); k2 = f(h / 2, y0 + k1 * h / 2); k3 = f(h / 2, y0 + k2 * h / 2); k4 = f(h, y0 + k3 * h)
print("Primer paso de RK4 (h = 0.5 ms):")
for nombre, kk in [("k1", k1), ("k2", k2), ("k3", k3), ("k4", k4)]:
    print(f"  {nombre} = [{kk[0]:10.2f} V/s, {kk[1]:8.3f} A/s]")
y1 = y0 + (k1 + 2 * k2 + 2 * k3 + k4) / 6 * h
print(f"  v_C(0.5 ms) = {y1[0]:.6f} V, i = {y1[1]:.6f} A;  v_C exacto = {vc_exacto(h):.6f} V")

t, y = rk4(f, 0, y0, tf, h)
pico = np.argmax(y[:, 0])
print(f"\nPico de v_C (RK4): {y[pico, 0]:.4f} V en t = {t[pico] * 1e3:.1f} ms;"
      f"  exacto: {V * (1 + np.exp(-alfa * np.pi / wd)):.4f} V en t = {np.pi / wd * 1e3:.2f} ms")
print(f"Máximo error de RK4 en v_C: {np.max(abs(y[:, 0] - vc_exacto(t))):.2e} V")
for hh in [1e-3, 2e-3]:
    tt_, yy = rk4(f, 0, y0, tf, hh)
    print(f"  con h = {hh * 1e3:.0f} ms: máximo error {np.max(abs(yy[:, 0] - vc_exacto(tt_))):.2e} V")

sol = solve_ivp(f, (0, tf), y0, method="RK45", rtol=1e-8, atol=1e-10, t_eval=t)
print(f"solve_ivp (RK45 adaptativo): {sol.t.size} puntos de salida, {sol.nfev} evaluaciones de f,"
      f" máximo error {np.max(abs(sol.y[0] - vc_exacto(t))):.2e} V")

fig, eje = plt.subplots(figsize=(6.4, 3.6))
tt = np.linspace(0, tf, 2000)
eje.plot(tt * 1e3, vc_exacto(tt), "k", lw=2, label="Exacta")
eje.plot(t[::6] * 1e3, y[::6, 0], "o", ms=3, label="RK4, h = 0.5 ms")
eje.axhline(V, color="gray", ls=":", lw=1)
eje.set_xlabel("$t$ (ms)")
eje.set_ylabel("$v_C$ (V)")
eje.grid(alpha=0.3)
eje.legend(fontsize=8)
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "circuito-rlc.png"
fig.savefig(salida, dpi=200)
print("Figura guardada en", salida)
