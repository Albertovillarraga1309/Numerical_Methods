"""Unidad 6 · Euler, Heun y punto medio para el polinomio del ejemplo 25.1: orden 1 frente a orden 2.

Chapra y Canale (2015), figura 25.11 (Euler y Heun para y' = -2x^3 + 12x^2 - 20x + 8.5).
Genera img/euler-heun-punto-medio.png.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from euler import euler, f, y_exacta
from heun_punto_medio import heun, punto_medio

metodos = {"Euler": euler, "Heun": heun, "Punto medio": punto_medio}

print("h = 0.5:")
print("   x   verdadero     Euler      Heun   Punto medio")
x, _ = euler(f, 0, 1, 4, 0.5)
res = {k: m(f, 0, 1, 4, 0.5)[1] for k, m in metodos.items()}
for i in range(len(x)):
    print(f"{x[i]:4.1f}  {y_exacta(x[i]):9.5f}  {res['Euler'][i]:8.5f}  {res['Heun'][i]:8.5f}"
          f"  {res['Punto medio'][i]:9.5f}")

print("\nError global en x = 3 (y = 4):")
print("    h       Euler      Heun   Punto medio   evaluaciones de f (Euler / Heun y PM)")
anterior = None
for h in [0.5, 0.25, 0.125, 0.0625]:
    errs = [abs(y_exacta(3.0) - m(f, 0, 1, 3, h)[1][-1]) for m in metodos.values()]
    n = int(round(3 / h))
    print(f"{h:7.4f}  {errs[0]:9.5f}  {errs[1]:8.5f}  {errs[2]:10.5f}   {n} / {2 * n}")
    if anterior:
        print("         cocientes:", "  ".join(f"{a / b:5.2f}" for a, b in zip(anterior, errs)))
    anterior = errs

xx = np.linspace(0, 4, 300)
fig, eje = plt.subplots(figsize=(6.4, 3.6))
eje.plot(xx, y_exacta(xx), "k", lw=2, label="Solución verdadera")
for (nombre, y), mk in zip(res.items(), ["o--", "s--", "^--"]):
    eje.plot(x, y, mk, ms=4, lw=1, label=f"{nombre}, h = 0.5")
eje.set_xlabel("$x$")
eje.set_ylabel("$y$")
eje.grid(alpha=0.3)
eje.legend(fontsize=8)
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "euler-heun-punto-medio.png"
fig.savefig(salida, dpi=200)
print("Figura guardada en", salida)
