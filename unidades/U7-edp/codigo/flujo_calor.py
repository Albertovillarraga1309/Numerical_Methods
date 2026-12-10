"""Unidad 7 · EDP · Variable secundaria: flujo de calor en la placa (ley de Fourier).

Ejemplo: Chapra y Canale (2015), ejemplo 29.2. Usa los resultados de Liebmann del ejemplo 29.1.
Placa de aluminio de 40 cm x 40 cm, k' = 0.49 cal/(s cm °C), dx = dy = 10 cm.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from liebmann import liebmann, placa


def flujo(T, k, dx, dy):
    """Flujo de calor en el interior con diferencias centradas (ecs. 29.14-29.18).

    Devuelve qx, qy, qn (magnitud) y theta (grados), de (filas-2) x (columnas-2).
    """
    qx = -k * (T[1:-1, 2:] - T[1:-1, :-2]) / (2 * dx)   # T(i+1, j) - T(i-1, j)
    qy = -k * (T[2:, 1:-1] - T[:-2, 1:-1]) / (2 * dy)   # T(i, j+1) - T(i, j-1)
    qn = np.sqrt(qx**2 + qy**2)                          # ec. 29.16
    theta = np.degrees(np.arctan2(qy, qx))               # ecs. 29.17 y 29.18
    return qx, qy, qn, theta


if __name__ == "__main__":
    T = placa(3, T_sup=100, T_inf=0, T_izq=75, T_der=50)
    liebmann(T, lam=1.5, es=1.0)
    qx, qy, qn, theta = flujo(T, k=0.49, dx=10, dy=10)
    print("nodo     qx       qy       qn     theta (°)")
    for j in range(3, 0, -1):
        for i in range(1, 4):
            print(f"({i},{j})  {qx[j-1, i-1]:7.3f}  {qy[j-1, i-1]:7.3f}  {qn[j-1, i-1]:6.3f}  {theta[j-1, i-1]:8.2f}")

    # figura: temperaturas y flechas de flujo (longitud proporcional a la magnitud)
    x = np.arange(0, 50, 10)
    X, Y = np.meshgrid(x[1:-1], x[1:-1])
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    ax.plot([0, 40, 40, 0, 0], [0, 0, 40, 40, 0], "k-")
    ax.plot(X, Y, "ko", ms=3)
    ax.quiver(X, Y, qx, qy, color="tab:red", angles="xy", scale_units="xy", scale=0.25, width=0.012)
    for j in range(1, 4):
        for i in range(1, 4):
            ax.text(10 * i + 1, 10 * j + 1.5, f"{T[j, i]:.2f}", fontsize=8)
    ax.text(20, 41.5, "100 °C", ha="center")
    ax.text(20, -3.5, "0 °C", ha="center")
    ax.text(-1.5, 20, "75 °C", ha="right", va="center")
    ax.text(41.5, 20, "50 °C", ha="left", va="center")
    ax.set_xlim(-9, 49)
    ax.set_ylim(-6, 45)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout()
    salida = Path(__file__).resolve().parent.parent / "img" / "flujo-calor.png"
    fig.savefig(salida, dpi=200)
    print("Figura guardada en", salida)
