"""Unidad 4 · Interpolación · Coeficientes (Vandermonde) e interpolación inversa.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos: sección 18.4 de Chapra y Canale (2015), f(x) = 1/x; y ejemplo propio (sensor IR).
"""
import numpy as np


def coef_vandermonde(x, y):
    """a0..an de f(x) = a0 + a1 x + ... + an x^n resolviendo el sistema (18.26)."""
    V = np.vander(np.asarray(x, float), increasing=True)   # columnas 1, x, x^2, ...
    return np.linalg.solve(V, y), np.linalg.cond(V)


# Interpolación inversa: ¿qué x da f(x) = 0.3? Parábola por x = 2, 3 y 4
a, _ = coef_vandermonde([2, 3, 4], [1 / 2, 1 / 3, 1 / 4])   # valores exactos de 1/x
print(f"f2(x) = {a[0]:.5f} + ({a[1]:.5f}) x + {a[2]:.6f} x²")
raices = np.roots([a[2], a[1], a[0] - 0.3])               # a2 x² + a1 x + (a0 - 0.3) = 0
print("raíces:", np.round(raices, 6), "  valor verdadero 1/0.3 =", round(1 / 0.3, 6))

# Condicionamiento de la matriz de Vandermonde con puntos equiespaciados en [0, 1]
for n in (3, 5, 10, 15, 20):
    _, c = coef_vandermonde(np.linspace(0, 1, n + 1), np.ones(n + 1))
    print(f"grado {n:2d}: cond(V) = {c:.2e}")

# Mecatrónica: sensor infrarrojo de distancia, tabla voltaje vs distancia (datos simulados)
d = np.array([10, 15, 20, 30, 40], float)          # cm
V = np.array([2.30, 1.65, 1.30, 0.92, 0.72])       # V
a, _ = coef_vandermonde(d[1:4], V[1:4])            # parábola con 15, 20, 30 cm
p = [a[2], a[1], a[0] - 1.10]                      # se busca d con V = 1.10 V
r = np.roots(p)
print(f"Sensor: V(d) = {a[0]:.5f} + ({a[1]:.6f}) d + {a[2]:.7f} d²")
print("raíces:", np.round(r, 3), "-> d =", round(float(r[(r > 15) & (r < 30)][0]), 3), "cm")
