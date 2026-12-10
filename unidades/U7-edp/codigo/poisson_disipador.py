"""Unidad 7 · EDP · Ecuación de Poisson: placa de aluminio que disipa el calor de un transistor.

Ejemplo propio (Electrónica). Placa cuadrada de 10 cm x 10 cm y 0.2 cm de espesor, con los cuatro
bordes a 25 °C (marco refrigerado). Un transistor disipa P = 10 W en la zona central 4 <= x, y <= 6 cm.
Se supone que las caras de la placa no pierden calor (estimación conservadora).
    d2T/dx2 + d2T/dy2 = -Q / k     (Q en W/cm^3 dentro de la zona, 0 fuera)
En diferencias (dx = dy = h):  4 T(i,j) - [suma de los 4 vecinos] = h^2 Q(i,j) / k
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve

from laplace_directo import sistema_laplace

L, espesor = 10.0, 0.2          # cm
k = 2.37                        # W/(cm °C), conductividad del aluminio
P = 10.0                        # W
T_borde = 25.0                  # °C

n = 39                          # nodos interiores por lado
h = L / (n + 1)                 # 0.25 cm
x = h * np.arange(1, n + 1)     # coordenadas de los nodos interiores
X, Y = np.meshgrid(x, x)        # filas = j (y), columnas = i (x)
fuente = (X >= 4) & (X <= 6) & (Y >= 4) & (Y <= 6)
area = fuente.sum() * h**2      # área que representan los nodos de la fuente
Q = P / (area * espesor)        # W/cm^3, así la potencia total es exactamente P
print(f"h = {h} cm, nodos con fuente = {fuente.sum()}, área = {area:.4f} cm^2, Q = {Q:.4f} W/cm^3")

A, b = sistema_laplace(T_borde, T_borde, T_borde, T_borde, n)  # bordes a 25 °C
b += (h**2 * Q / k) * fuente.ravel()    # término de Poisson: lo único nuevo
T = spsolve(csr_matrix(A), b).reshape(n, n)
print(f"Temperatura máxima: {T.max():.2f} °C en el centro (x, y) = (5, 5) cm")
print(f"Temperatura en (5, 8) cm: {T[np.isclose(x, 8)][0][np.isclose(x, 5)][0]:.2f} °C")

completo = np.full((n + 2, n + 2), T_borde)
completo[1:-1, 1:-1] = T
xx = np.linspace(0, L, n + 2)
fig, ax = plt.subplots(figsize=(5, 4.2))
c = ax.contourf(xx, xx, completo, levels=20, cmap="inferno")
fig.colorbar(c, ax=ax, label="T (°C)")
ax.plot([4, 6, 6, 4, 4], [4, 4, 6, 6, 4], "w--", lw=1)
ax.set_xlabel("x (cm)")
ax.set_ylabel("y (cm)")
ax.set_title("Poisson: transistor de 10 W en una placa de aluminio")
ax.set_aspect("equal")
fig.tight_layout()
salida = Path(__file__).resolve().parent.parent / "img" / "poisson-disipador.png"
fig.savefig(salida, dpi=200)
print("Figura guardada en", salida)
