"""Unidad 7 · EDP · Placa de Laplace con mallas cada vez más finas.

Usa sistema_laplace() de laplace_directo.py. Muestra:
  1) cómo cambia la temperatura en (x, y) = (10, 30) cm al refinar la malla;
  2) el mapa de temperaturas con una malla fina (figura placa-temperatura.png).
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse.linalg import spsolve
from scipy.sparse import csr_matrix

from laplace_directo import sistema_laplace

bordes = dict(T_sup=100, T_inf=0, T_izq=75, T_der=50)

print("  n   incógnitas   T(10, 30)")
for n in [3, 7, 15, 31, 63]:          # con n = 4m - 1, el punto (10, 30) cm es un nodo
    A, b = sistema_laplace(n=n, **bordes)
    T = spsolve(csr_matrix(A), b)       # A es dispersa: casi todos sus elementos son 0
    m = (n + 1) // 4                    # (10, 30) cm = nodo i = m, j = 3m
    punto = T.reshape(n, n)[3 * m - 1, m - 1]
    print(f"{n:3d}   {n * n:10d}   {punto:9.4f}")

# mapa de temperaturas con n = 63 (incluye los bordes para el gráfico)
n = 63
A, b = sistema_laplace(n=n, **bordes)
T = spsolve(csr_matrix(A), b).reshape(n, n)
completo = np.zeros((n + 2, n + 2))
completo[1:-1, 1:-1] = T
completo[-1, :] = 100          # borde superior
completo[0, :] = 0             # borde inferior
completo[:, 0] = 75            # izquierdo
completo[:, -1] = 50           # derecho
x = np.linspace(0, 40, n + 2)  # placa de 40 cm x 40 cm

fig, ax = plt.subplots(figsize=(5, 4.2))
c = ax.contourf(x, x, completo, levels=20, cmap="inferno")
ax.contour(x, x, completo, levels=[10, 25, 50, 75], colors="white", linewidths=0.8)
fig.colorbar(c, ax=ax, label="T (°C)")
ax.set_xlabel("x (cm)")
ax.set_ylabel("y (cm)")
ax.set_title(f"Ecuación de Laplace, malla de {n}×{n} nodos interiores")
ax.set_aspect("equal")
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "placa-temperatura.png"
fig.savefig(salida, dpi=200)
print("Figura guardada en", salida)
