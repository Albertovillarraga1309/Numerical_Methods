"""Unidad 4 · Ajuste de curvas · Intervalos de confianza de a0 y a1 (para profundizar).

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos: ejemplo 17.7 y tabla 17.2 de Chapra y Canale (2015).
"""
import numpy as np
from scipy import stats

v_medida = np.array([10.00, 16.30, 23.00, 27.50, 31.00, 35.60, 39.00, 41.50,
                     42.90, 45.00, 46.00, 45.50, 46.00, 49.00, 50.00])
v_modelo = np.array([8.953, 16.405, 22.607, 27.769, 32.065, 35.641, 38.617, 41.095,
                     43.156, 44.872, 46.301, 47.490, 48.479, 49.303, 49.988])  # tabla 17.2 b)
n = len(v_medida)
Z = np.column_stack([np.ones(n), v_medida])
ZtZ_inv = np.linalg.inv(Z.T @ Z)              # aquí sí interesa la inversa (ec. 17.26)
a = ZtZ_inv @ (Z.T @ v_modelo)
e = v_modelo - Z @ a
syx = np.sqrt(np.sum(e**2) / (n - 2))
s_a = np.sqrt(np.diag(ZtZ_inv) * syx**2)      # errores estándar de a0 y a1 (ec. 17.27)
t = stats.t.ppf(0.975, n - 2)                 # t de Student, 95 %, n-2 grados de libertad
print("[Z]^T[Z] =\n", Z.T @ Z)
print(f"a0 = {a[0]:.5f}, a1 = {a[1]:.6f}, s_y/x = {syx:.6f}")
print(f"s(a0) = {s_a[0]:.6f}, s(a1) = {s_a[1]:.6f}, t = {t:.6f}")
for nombre, ai, si in zip(("a0", "a1"), a, s_a):
    print(f"{nombre} = {ai:.5f} ± {t * si:.5f}  ->  [{ai - t*si:.5f}, {ai + t*si:.5f}]")
