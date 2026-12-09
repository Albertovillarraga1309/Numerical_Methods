"""Unidad 6 · Carga de un condensador en un circuito RC con el método de Euler (ejemplo propio).

dv/dt = (V - v) / (R C),  v(0) = 0.  Solución exacta: v = V (1 - e^{-t/RC}).
Muestra el orden 1 de Euler y su inestabilidad cuando h > 2 RC.
Genera img/rc-euler.png.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from euler import euler

V, R, C = 5.0, 1e3, 100e-6           # V, ohm, F
tau = R * C                          # constante de tiempo: 0.1 s


def f(t, v):
    return (V - v) / tau


def exacta(t):
    return V * (1 - np.exp(-t / tau))


print(f"tau = RC = {tau:.3f} s;  v exacto en t = 0.2 s: {exacta(0.2):.5f} V")
print("     h (s)   v(0.2) Euler   error (V)")
for h in [0.05, 0.02, 0.01, 0.005]:
    t, v = euler(f, 0.0, 0.0, 0.2, h)
    print(f"{h:10.3f}  {v[-1]:13.5f}  {exacta(0.2) - v[-1]:10.5f}")

print("\nPrimeros pasos con h = 0.02 s:")
t, v = euler(f, 0.0, 0.0, 0.2, 0.02)
for i in range(4):
    print(f"  t = {t[i]:.2f}  v = {v[i]:.5f}  pendiente = {f(t[i], v[i]):.4f} V/s")

print("\nFactor de amplificación del error 1 - h/RC:")
for h in [0.05, 0.125, 0.25]:
    print(f"  h = {h:.3f} s: 1 - h/RC = {1 - h / tau:5.2f}")

fig, ejes = plt.subplots(1, 2, figsize=(10, 3.4))
tt = np.linspace(0, 1.0, 300)
for eje, pasos in zip(ejes, [[0.05, 0.02], [0.125, 0.25]]):
    eje.plot(tt, exacta(tt), "k", lw=2, label="Exacta")
    for h in pasos:
        t, v = euler(f, 0.0, 0.0, 1.0, h)
        eje.plot(t, v, "o--", ms=3, lw=1, label=f"Euler, h = {h} s")
    eje.set_xlabel("$t$ (s)")
    eje.grid(alpha=0.3)
    eje.legend(fontsize=8)
ejes[0].set_ylabel("$v_C$ (V)")
ejes[0].set_title("h < RC: converge", fontsize=10)
ejes[1].set_title("h > RC: oscila; h > 2RC: diverge", fontsize=10)
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "rc-euler.png"
fig.savefig(salida, dpi=200)
print("Figura guardada en", salida)
