"""Unidad 7 · Cierre del curso · Comparación de métodos: exactitud, convergencia y costo.

Ejecutar:  python comparacion_metodos.py
Reúne en un solo programa tres comparaciones del curso con problemas de solución exacta conocida:
  1. Raíces (Unidad 2):        f(x) = e^{-x} - x,      raíz 0.56714329040978...
  2. Integración (Unidad 5):   int_0^1 e^x dx = e - 1
  3. EDO (Unidad 6):           y' = y cos x, y(0) = 1, exacta y = e^{sen x}, hasta x = 2
El costo se mide en evaluaciones de la función, que es lo que domina en problemas reales.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullFormatter

# ---------------------------------------------------------------- 1. Raíces
f = lambda x: np.exp(-x) - x
df = lambda x: -np.exp(-x) - 1
raiz = 0.56714329040978387

errores = {"Bisección": [], "Newton-Raphson": [], "Secante": []}
a, b = 0.0, 1.0
for _ in range(7):                               # bisección
    m = (a + b) / 2
    errores["Bisección"].append(abs(raiz - m))
    a, b = (a, m) if f(a) * f(m) < 0 else (m, b)
x = 0.0
for _ in range(4):                               # Newton
    x = x - f(x) / df(x)
    errores["Newton-Raphson"].append(abs(raiz - x))
x0, x1 = 0.0, 1.0
for _ in range(6):                               # secante
    x0, x1 = x1, x1 - f(x1) * (x0 - x1) / (f(x0) - f(x1))
    errores["Secante"].append(abs(raiz - x1))

print("1. Raíces de e^(-x) - x: error verdadero |Et| en cada iteración")
for nombre, e in errores.items():
    print(f"   {nombre:15s}" + "  ".join(f"{v:.1e}" for v in e))
print("   Cota (b-a)/2^i " + "  ".join(f"{1 / 2**i:.1e}" for i in range(1, 8)))
print("   Orden observado p = ln(E[i+1]/E[i]) / ln(E[i]/E[i-1]):")
print("   (en bisección el error no baja con regularidad; solo su cota se divide entre 2)")
for nombre, e in list(errores.items())[1:]:
    e = np.array(e)
    e = e[e > 1e-15]
    p = np.log(e[2:] / e[1:-1]) / np.log(e[1:-1] / e[:-2])
    print(f"   {nombre:15s}" + "  ".join(f"{v:.2f}" for v in p))

# ---------------------------------------------------------------- 2. Integración
g = lambda x: np.exp(x)
I = np.e - 1
print("\n2. Integral de e^x entre 0 y 1 (= e - 1): error verdadero")
print("    n   evaluaciones   trapecio     Simpson 1/3")
ns = [2, 4, 8, 16, 32, 64]
E_tr, E_si = [], []
for n in ns:
    x = np.linspace(0, 1, n + 1)
    y = g(x)
    h = 1 / n
    tr = h / 2 * (y[0] + 2 * y[1:-1].sum() + y[-1])
    si = h / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1])
    E_tr.append(abs(I - tr))
    E_si.append(abs(I - si))
    print(f"   {n:2d}   {n + 1:6d}       {E_tr[-1]:.2e}    {E_si[-1]:.2e}")
print("   cociente al duplicar n: trapecio " + " ".join(f"{E_tr[i] / E_tr[i + 1]:.1f}" for i in range(len(ns) - 1)))
print("                           Simpson  " + " ".join(f"{E_si[i] / E_si[i + 1]:.1f}" for i in range(len(ns) - 1)))

# ---------------------------------------------------------------- 3. EDO
F = lambda x, y: y * np.cos(x)
exacta = np.exp(np.sin(2.0))


def euler(h):
    x, y = 0.0, 1.0
    for _ in range(int(round(2 / h))):
        y += h * F(x, y)
        x += h
    return y


def heun(h):
    x, y = 0.0, 1.0
    for _ in range(int(round(2 / h))):
        k1 = F(x, y)
        k2 = F(x + h, y + h * k1)
        y += h * (k1 + k2) / 2
        x += h
    return y


def rk4(h):
    x, y = 0.0, 1.0
    for _ in range(int(round(2 / h))):
        k1 = F(x, y)
        k2 = F(x + h / 2, y + h * k1 / 2)
        k3 = F(x + h / 2, y + h * k2 / 2)
        k4 = F(x + h, y + h * k3)
        y += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        x += h
    return y


print("\n3. EDO y' = y cos x, y(0) = 1: error verdadero en x = 2")
print("   pasos   Euler      Heun       RK4")
pasos = [4, 8, 16, 32, 64]
E_edo = {"Euler": [], "Heun": [], "RK4": []}
for N in pasos:
    h = 2 / N
    for nombre, met in [("Euler", euler), ("Heun", heun), ("RK4", rk4)]:
        E_edo[nombre].append(abs(exacta - met(h)))
    print(f"   {N:4d}   " + "   ".join(f"{E_edo[m][-1]:.2e}" for m in E_edo))
print("   cociente al duplicar los pasos:")
for nombre, e in E_edo.items():
    print(f"   {nombre:6s}" + " ".join(f"{e[i] / e[i + 1]:.1f}" for i in range(len(pasos) - 1)))
evals = {"Euler": 1, "Heun": 2, "RK4": 4}        # evaluaciones de f por paso
print("   Con 64 evaluaciones de f:")
print(f"   Euler (64 pasos) {E_edo['Euler'][4]:.1e}, Heun (32 pasos) {E_edo['Heun'][3]:.1e}, "
      f"RK4 (16 pasos) {E_edo['RK4'][2]:.1e}")

# ---------------------------------------------------------------- Figura: error frente a costo
fig, ax = plt.subplots(1, 2, figsize=(8.6, 3.4))
ax[0].loglog([n + 1 for n in ns], E_tr, "o-", label="Trapecio (orden 2)")
ax[0].loglog([n + 1 for n in ns], E_si, "s-", label="Simpson 1/3 (orden 4)")
ax[0].set_title(r"Integración: $\int_0^1 e^x\,dx$", fontsize=10)
for nombre, marca in [("Euler", "o-"), ("Heun", "^-"), ("RK4", "s-")]:
    ax[1].loglog([evals[nombre] * N for N in pasos], E_edo[nombre], marca,
                 label=f"{nombre} (orden {dict(Euler=1, Heun=2, RK4=4)[nombre]})")
ax[1].set_title(r"EDO: $y'=y\cos x$, error en $x=2$", fontsize=10)
for a_ in ax:
    a_.set_xlabel("Evaluaciones de la función (costo)")
    a_.set_ylabel("Error verdadero")
    a_.grid(True, which="both", alpha=0.3)
    a_.xaxis.set_minor_formatter(NullFormatter())    # sin rótulos en las marcas menores
    a_.legend(fontsize=8)
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "comparacion-orden.png"
fig.savefig(salida, dpi=200)
print("\nFigura guardada en", salida)
