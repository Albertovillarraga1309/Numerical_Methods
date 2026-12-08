"""Unidad 3 · Sistemas lineales · Malla de resistencias: Jacobi, Gauss-Seidel y SOR.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo propio. Una malla cuadrada de resistencias iguales tiene N x N nodos
internos; el borde superior está a 10 V y los otros tres bordes a 0 V. Por la
ley de corrientes de Kirchhoff, el voltaje de cada nodo interno es el promedio
de sus cuatro vecinos: 4 V[i,j] - V[i-1,j] - V[i+1,j] - V[i,j-1] - V[i,j+1] = 0.
(Las mismas ecuaciones dan la temperatura de una placa: Unidad 7.)
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def resolver_malla(N, metodo="gs", w=1.0, tol=1e-6, max_iter=20000):
    """Itera sobre los nodos sin armar la matriz (solo se guardan los voltajes).
    metodo: 'jacobi' o 'gs' (con w != 1 es SOR). Para cuando el mayor cambio
    de voltaje en una iteración es menor que tol (V). Devuelve (V, iteraciones)."""
    V = np.zeros((N + 2, N + 2))
    V[0, :] = 10.0                                # borde superior a 10 V
    V_nuevo = V.copy()                            # solo lo usa Jacobi
    for k in range(1, max_iter + 1):
        anterior = V.copy() if metodo == "jacobi" else V
        cambio = 0.0
        for i in range(1, N + 1):
            for j in range(1, N + 1):
                nuevo = (anterior[i - 1, j] + anterior[i + 1, j]
                         + anterior[i, j - 1] + anterior[i, j + 1]) / 4
                if metodo != "jacobi":
                    nuevo = w * nuevo + (1 - w) * V[i, j]      # relajación
                cambio = max(cambio, abs(nuevo - V[i, j]))
                if metodo == "jacobi":
                    V_nuevo[i, j] = nuevo
                else:
                    V[i, j] = nuevo
        if metodo == "jacobi":
            V[1:-1, 1:-1] = V_nuevo[1:-1, 1:-1]
        if cambio < tol:
            return V, k
    return V, max_iter


if __name__ == "__main__":
    N = 20                                        # 400 incógnitas

    # Solución de referencia con un método directo (matriz de 400 x 400)
    n = N * N
    A = np.zeros((n, n))
    b = np.zeros(n)
    idx = lambda i, j: (i - 1) * N + (j - 1)
    for i in range(1, N + 1):
        for j in range(1, N + 1):
            A[idx(i, j), idx(i, j)] = 4
            for di, dj in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ii, jj = i + di, j + dj
                if 1 <= ii <= N and 1 <= jj <= N:
                    A[idx(i, j), idx(ii, jj)] = -1
                elif ii == 0:
                    b[idx(i, j)] += 10.0
    x = np.linalg.solve(A, b)
    print(f"Directo: V en el centro = {x[idx(N // 2, N // 2)]:.6f} V;",
          f"elementos no nulos de A: {np.count_nonzero(A)} de {n * n}")

    w_opt = 2 / (1 + math.sin(math.pi / (N + 1)))
    for nombre, metodo, w in [("Jacobi", "jacobi", 1.0), ("Gauss-Seidel", "gs", 1.0),
                              ("SOR w = 1.5", "gs", 1.5), (f"SOR w = {w_opt:.3f}", "gs", w_opt)]:
        V, it = resolver_malla(N, metodo, w)
        error = np.max(np.abs(V[1:-1, 1:-1].ravel() - x))
        print(f"{nombre:14s}: {it:4d} iteraciones, error máximo = {error:.1e} V")

    ws = np.arange(1.0, 1.96, 0.05)
    its = [resolver_malla(N, "gs", w)[1] for w in ws]
    for w, k in zip(ws, its):
        print(f"w = {w:.2f}: {k:4d} iteraciones")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    im = ax[0].imshow(V, cmap="viridis", origin="upper")
    fig.colorbar(im, ax=ax[0], label="V (voltios)")
    ax[0].set(title="Voltajes en la malla (N = 20)", xticks=[], yticks=[])
    ax[1].plot(ws, its, "o-")
    ax[1].axvline(w_opt, color="tab:red", ls="--", label=f"ω óptimo ≈ {w_opt:.3f}")
    ax[1].set(xlabel="factor de relajación ω", ylabel="iteraciones",
              title="Gauss-Seidel con relajación (SOR)")
    ax[1].legend()
    ax[1].grid(True)
    fig.tight_layout()
    ruta = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "img", "malla-sor.png")
    fig.savefig(ruta, dpi=150)
    print("Figura guardada en img/malla-sor.png")
