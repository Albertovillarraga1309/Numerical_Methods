"""Unidad 4 · Ajuste de curvas · Linealización de modelos no lineales.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos: ejemplo 17.4 y tabla 17.3 de Chapra y Canale (2015) (potencias) y
datos propios simulados (descarga RC y servidor que se satura).
"""
import numpy as np
from regresion_lineal import regresion_lineal

# 1) Potencias y = a2 x^b2  ->  log y = log a2 + b2 log x   (ej. 17.4)
x = np.array([1, 2, 3, 4, 5], float)
y = np.array([0.5, 1.7, 3.4, 5.7, 8.4])
A, B, *_ = regresion_lineal(np.log10(x), np.log10(y))
a2, b2 = 10**A, B
print(f"Potencias:   log y = {A:.4f} + {B:.4f} log x  ->  y = {a2:.4f} x^{b2:.4f}")

# 2) Exponencial v = V0 e^(-t/tau)  ->  ln v = ln V0 - (1/tau) t   (descarga RC)
t = np.array([0, 1, 2, 3, 4, 5, 6], float)                 # ms
v = np.array([5.02, 3.08, 1.82, 1.13, 0.66, 0.41, 0.25])   # V
A, B, *_ = regresion_lineal(t, np.log(v))
V0, tau = np.exp(A), -1 / B
print(f"Exponencial: ln v = {A:.4f} + ({B:.4f}) t  ->  V0 = {V0:.4f} V, tau = {tau:.4f} ms")

# 3) Razón de crecimiento X = a3 N/(b3 + N)  ->  1/X = 1/a3 + (b3/a3)(1/N)   (servidor)
N = np.array([1, 2, 5, 10, 20, 50, 100], float)            # usuarios simultáneos
X = np.array([95, 172, 330, 488, 645, 800, 868], float)    # peticiones/s
A, B, *_ = regresion_lineal(1 / N, 1 / X)
a3, b3 = 1 / A, B / A
print(f"Saturación:  1/X = {A:.6f} + {B:.6f} (1/N)  ->  a3 = {a3:.1f}, b3 = {b3:.3f}")

if __name__ == "__main__":
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.5, 3))
    xx = np.linspace(1, 5, 100)
    ax[0].plot(x, y, "o", label="datos")
    ax[0].plot(xx, a2 * xx**b2, "-", label=f"$y={a2:.3f}x^{{{b2:.3f}}}$")
    ax[0].set_xlabel("$x$"); ax[0].set_ylabel("$y$"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[0].set_title("a) datos originales")
    ax[1].plot(np.log10(x), np.log10(y), "o")
    lx = np.linspace(0, 0.7, 10)
    ax[1].plot(lx, np.log10(a2) + b2 * lx, "-")
    ax[1].set_xlabel(r"$\log x$"); ax[1].set_ylabel(r"$\log y$"); ax[1].grid(alpha=0.3)
    ax[1].set_title("b) datos transformados")
    fig.tight_layout()
    fig.savefig("../img/linealizacion-potencias.png", dpi=200)
