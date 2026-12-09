"""Unidad 3 · Sistemas lineales · Matriz inversa con la descomposición LU.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplos: Chapra y Canale (2015), ejemplo 10.3 y sección 12.4 (masas y resortes).
"""
import numpy as np

from lu_doolittle import lu_doolittle, lu_resolver


def inversa(A):
    """Inversa columna por columna: [A]{x} = {e_j} para cada vector unitario e_j."""
    n = A.shape[0]
    L, U = lu_doolittle(A)                        # se factoriza UNA sola vez
    Ainv = np.zeros((n, n))
    for j in range(n):
        e = np.zeros(n)
        e[j] = 1.0
        Ainv[:, j] = lu_resolver(L, U, e)
    return Ainv


if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)
    A = np.array([[3, -0.1, -0.2], [0.1, 7, -0.3], [0.3, -0.2, 10]])
    Ainv = inversa(A)
    print("[A]^-1 =\n", Ainv)
    print("[A][A]^-1 =\n", A @ Ainv)

    # Tres masas colgadas de resortes (Chapra y Canale, 2015, sección 12.4)
    k, g = 10.0, 9.81
    K = np.array([[3 * k, -2 * k, 0], [-2 * k, 3 * k, -k], [0, -k, k]])
    m = np.array([2.0, 3.0, 2.5])
    W = m * g                                     # pesos (N)
    L, U = lu_doolittle(K)
    print("Desplazamientos x (m):", lu_resolver(L, U, W))
    Kinv = inversa(K)
    print("[K]^-1 (m/N) =\n", Kinv)
    # Respuesta a una carga extra de 5 kg en la masa 3, sin resolver de nuevo
    print("Desplazamiento adicional por 5 kg en m3:", Kinv[:, 2] * 5 * g)
