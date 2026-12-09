"""Unidad 6 · Error contra trabajo computacional: Euler, Heun, Ralston y RK4.

Chapra y Canale (2015), ejemplo 25.8 y figura 25.16: y' = 4 e^{0.8x} - 0.5 y, y(0) = 2, error en x = 4.
Trabajo = (evaluaciones de f por paso) x (número de pasos) (ec. E25.8.1).
Genera img/error-trabajo.png.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from euler import euler
from heun_punto_medio import heun, f, y_exacta
from runge_kutta import rk2, rk4

metodos = [("Euler", euler, 1), ("Heun", heun, 2),
           ("Ralston", lambda *a: rk2(*a, a2=2 / 3), 2), ("RK4", rk4, 4)]
pasos = [1, 0.5, 0.25, 0.125, 0.0625, 0.03125]
yv = y_exacta(4.0)
print(f"y(4) exacta = {yv:.5f}")
print("   h       Euler        Heun      Ralston        RK4      (|et| en %)")
tabla = {}
for h in pasos:
    fila = []
    for nombre, metodo, nf in metodos:
        y = np.atleast_1d(metodo(f, 0.0, 2.0, 4.0, h)[1])[-1]
        e = abs((yv - y) / yv) * 100
        tabla.setdefault(nombre, []).append((nf * 4 / h, e))
        fila.append(e)
    print(f"{h:7.4f}  " + "  ".join(f"{e:10.2e}" for e in fila))

print("\nCociente de errores al dividir h entre 2 (de h = 0.25 a 0.125):")
for nombre, _, _ in metodos:
    e = [t[1] for t in tabla[nombre]]
    print(f"  {nombre:8s} {e[2] / e[3]:6.2f}")

print("\nCon 64 evaluaciones de f:")
for nombre, _, _ in metodos:
    for trabajo, e in tabla[nombre]:
        if trabajo == 64:
            print(f"  {nombre:8s} |et| = {e:.2e} %")

fig, eje = plt.subplots(figsize=(6.4, 3.8))
for (nombre, _, _), mk in zip(metodos, ["o-", "s-", "^-", "d-"]):
    w, e = zip(*tabla[nombre])
    eje.loglog(w, e, mk, ms=4, label=nombre)
eje.set_xlabel("Trabajo computacional (evaluaciones de $f$)")
eje.set_ylabel("$|\\varepsilon_t|$ en $x=4$ (%)")
eje.grid(alpha=0.3, which="both")
eje.legend(fontsize=8)
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "error-trabajo.png"
fig.savefig(salida, dpi=200)
print("Figura guardada en", salida)
