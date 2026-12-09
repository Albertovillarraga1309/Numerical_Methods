"""Unidad 4 · Ajuste de curvas · Mínimos cuadrados lineales en general: [Z]^T [Z] {a} = [Z]^T {y}.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos: ejemplo 17.6 de Chapra y Canale (2015) y datos propios simulados (servidor).
"""
import numpy as np


def minimos_cuadrados(Z, y):
    """Ecuaciones normales (17.25). Z: n x (m+1), una columna por cada z_j."""
    Z, y = np.asarray(Z, float), np.asarray(y, float)
    ZtZ = Z.T @ Z                       # matriz simétrica (m+1) x (m+1)
    Zty = Z.T @ y
    a = np.linalg.solve(ZtZ, Zty)
    e = y - Z @ a                       # residuos
    n, p = Z.shape
    syx = np.sqrt(np.sum(e**2) / (n - p))
    r2 = 1 - np.sum(e**2) / np.sum((y - y.mean()) ** 2)
    return a, syx, r2, ZtZ, Zty


# Ejemplo 17.6: y = a0 + a1 x1 + a2 x2
x1 = np.array([0, 2, 2.5, 1, 4, 7])
x2 = np.array([0, 1, 2, 3, 6, 2])
y = np.array([5, 10, 9, 0, 3, 27])
Z = np.column_stack([np.ones_like(x1), x1, x2])   # z0 = 1, z1 = x1, z2 = x2
a, syx, r2, ZtZ, Zty = minimos_cuadrados(Z, y)
print("[Z]^T[Z] =\n", ZtZ, "\n[Z]^T{y} =", Zty)
print(f"a0 = {a[0]:.4f}, a1 = {a[1]:.4f}, a2 = {a[2]:.4f}")

# Aplicación (Sistemas): tiempo de respuesta T (ms) vs usuarios U y tamaño S (kB)
U = np.array([10, 20, 30, 40, 50, 10, 20, 30, 40, 50], float)
S = np.array([50, 50, 50, 50, 50, 200, 200, 200, 200, 200], float)
T = np.array([31.2, 42.1, 50.8, 61.9, 70.2, 59.6, 71.4, 79.9, 91.2, 100.7])
a, syx, r2, *_ = minimos_cuadrados(np.column_stack([np.ones_like(U), U, S]), T)
print(f"Servidor: T = {a[0]:.3f} + {a[1]:.4f} U + {a[2]:.4f} S   "
      f"s_y/x = {syx:.3f} ms   r² = {r2:.5f}")
print(f"Predicción U = 35, S = 120 kB: T = {a[0] + a[1]*35 + a[2]*120:.1f} ms")

# El mismo método ajusta la parábola del ejemplo 17.5 con z0 = 1, z1 = x, z2 = x²
x = np.array([0, 1, 2, 3, 4, 5], float)
yp = np.array([2.1, 7.7, 13.6, 27.2, 40.9, 61.1])
a, *_ = minimos_cuadrados(np.column_stack([x**0, x, x**2]), yp)
print(f"Parábola con [Z]: a = {np.round(a, 5)}")
# np.linalg.lstsq resuelve el mismo problema sin formar [Z]^T[Z] (más estable)
print("np.linalg.lstsq:", np.round(np.linalg.lstsq(np.column_stack([x**0, x, x**2]), yp, rcond=None)[0], 5))
