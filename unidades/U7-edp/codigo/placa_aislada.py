"""Unidad 7 · EDP · Placa con el borde inferior aislado (condición de Neumann).

Ejemplo: Chapra y Canale (2015), ejemplo 29.3. Los nodos del borde aislado (j = 0) también son
incógnitas: con un nodo imaginario T(i,-1) = T(i,1) (derivada cero) la ecuación 29.8 queda
    T(i+1,0) + T(i-1,0) + 2 T(i,1) - 4 T(i,0) = 0
"""
import numpy as np


def sistema_aislado_abajo(T_sup, T_izq, T_der, n):
    """Arma A T = b: n x n nodos interiores más n nodos del borde inferior aislado.

    Filas j = 0 (borde aislado) a j = n; numeración k = j n + (i - 1).
    """
    N = (n + 1) * n
    A = np.zeros((N, N))
    b = np.zeros(N)
    for j in range(0, n + 1):
        for i in range(1, n + 1):
            k = j * n + (i - 1)
            A[k, k] = 4.0
            vecinos = [(i + 1, j, 1), (i - 1, j, 1), (i, j + 1, 1), (i, j - 1, 1)]
            if j == 0:                 # nodo del borde aislado: T(i,-1) = T(i,1)
                vecinos = [(i + 1, 0, 1), (i - 1, 0, 1), (i, 1, 2)]
            for ii, jj, c in vecinos:
                if ii == 0:
                    b[k] += c * T_izq
                elif ii == n + 1:
                    b[k] += c * T_der
                elif jj == n + 1:
                    b[k] += c * T_sup
                else:
                    A[k, jj * n + (ii - 1)] -= c
    return A, b


if __name__ == "__main__":
    n = 3
    A, b = sistema_aislado_abajo(T_sup=100, T_izq=75, T_der=50, n=n)
    print(A.astype(int))
    print("b =", b)
    T = np.linalg.solve(A, b).reshape(n + 1, n)
    for j in range(n, -1, -1):
        print("  ".join(f"T{i}{j} = {T[j, i - 1]:6.2f}" for i in range(1, n + 1)))
