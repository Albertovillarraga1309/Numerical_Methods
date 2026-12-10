"""Unidad 7 · EDP · Ecuación de Laplace en una placa: malla y solución directa.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo: placa calentada de Chapra y Canale (2015), sección 29.2 y ejemplo 29.1.
"""
import numpy as np


def sistema_laplace(T_sup, T_inf, T_izq, T_der, n):
    """Arma A T = b para una malla de n x n nodos interiores (Dirichlet en los 4 bordes).

    Ecuación de cada nodo (laplaciano de 5 puntos, dx = dy):
        4 T[i,j] - T[i+1,j] - T[i-1,j] - T[i,j+1] - T[i,j-1] = 0
    Numeración: k = (j-1) n + (i-1); i crece hacia la derecha y j hacia arriba.
    """
    N = n * n
    A = np.zeros((N, N))
    b = np.zeros(N)
    for j in range(1, n + 1):
        for i in range(1, n + 1):
            k = (j - 1) * n + (i - 1)
            A[k, k] = 4.0
            for ii, jj in [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]:
                if ii == 0:
                    b[k] += T_izq          # vecino en el borde izquierdo: valor conocido
                elif ii == n + 1:
                    b[k] += T_der
                elif jj == 0:
                    b[k] += T_inf
                elif jj == n + 1:
                    b[k] += T_sup
                else:
                    A[k, (jj - 1) * n + (ii - 1)] = -1.0   # vecino interior: incógnita
    return A, b


if __name__ == "__main__":
    n = 3
    A, b = sistema_laplace(T_sup=100, T_inf=0, T_izq=75, T_der=50, n=n)
    print("Matriz A:")
    print(A.astype(int))
    print("b =", b)
    T = np.linalg.solve(A, b)             # eliminación de Gauss (LU) de la Unidad 3
    print("\nTemperaturas interiores (fila superior arriba):")
    malla = T.reshape(n, n)               # fila j = 1 abajo, j = n arriba
    for j in range(n, 0, -1):
        print("  ".join(f"T{i}{j} = {malla[j - 1, i - 1]:8.4f}" for i in range(1, n + 1)))
