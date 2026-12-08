"""Unidad 3 · Sistemas lineales · Convergencia de Jacobi y Gauss-Seidel.

Calcula la dominancia diagonal y el radio espectral de las matrices de
iteración, y muestra que el orden de las ecuaciones decide la convergencia
(sistema de la figura 11.5 de Chapra y Canale, 2015).
"""
import numpy as np

from gauss_seidel import gauss_seidel
from jacobi import jacobi


def diagonal_dominante(A):
    """True si |a_ii| > sum_{j != i} |a_ij| en todas las filas (ec. 11.10)."""
    A = np.abs(np.asarray(A, float))
    return bool(np.all(2 * np.diag(A) > A.sum(axis=1)))


def radios_espectrales(A):
    """Radio espectral de T_J = -D^-1 (L+U) y de T_GS = -(D+L)^-1 U."""
    A = np.asarray(A, float)
    D = np.diag(np.diag(A))
    L, U = np.tril(A, -1), np.triu(A, 1)
    TJ = -np.linalg.solve(D, L + U)
    TGS = -np.linalg.solve(D + L, U)
    rho = lambda T: max(abs(np.linalg.eigvals(T)))
    return rho(TJ), rho(TGS)


casos = {
    "Ejemplo 11.3": ([[3, -0.1, -0.2], [0.1, 7, -0.3], [0.3, -0.2, 10]], [7.85, -19.3, 71.4]),
    "Fig. 11.5, orden u, v": ([[11, 13], [11, -9]], [286, 99]),
    "Fig. 11.5, orden v, u": ([[11, -9], [11, 13]], [99, 286]),
}
for nombre, (A, b) in casos.items():
    rJ, rGS = radios_espectrales(A)
    _, itJ, hJ = jacobi(A, b, es=1e-4, max_iter=200)
    _, itG, hG = gauss_seidel(A, b, es=1e-4, max_iter=200)
    print(f"{nombre}: diagonal dominante = {diagonal_dominante(A)}")
    print(f"   rho(T_J) = {rJ:.4f}   rho(T_GS) = {rGS:.4f}")
    if rJ < 1:
        print(f"   Jacobi: {itJ} iter., x = {np.round(hJ[-1], 4)}")
    if rGS < 1:
        print(f"   Gauss-Seidel: {itG} iter., x = {np.round(hG[-1], 4)}")
    print("   Primeras iteraciones de Gauss-Seidel:",
          "; ".join(f"({v[0]:.3f}, {v[1]:.3f})" for v in hG[1:5]))
