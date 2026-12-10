"""Unidad 7 · EDP · Método de Liebmann (Gauss-Seidel con sobrerrelajación) para Laplace.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Ejemplo: Chapra y Canale (2015), ejemplo 29.1 (placa de la figura 29.4).
"""
import numpy as np


def liebmann(T, lam=1.5, es=1.0, max_iter=1000):
    """Resuelve Laplace en el interior de T: Gauss-Seidel con sobrerrelajación.

    T: arreglo (filas j, columnas i) con los bordes fijos (Dirichlet) y una
       estimación inicial en el interior. Se modifica en el lugar.
    lam: factor de sobrerrelajación, 1 <= lam < 2 (ec. 29.12).
    es: criterio de parada, en %, para el error aproximado de cada nodo (ec. 29.13).
    Devuelve el número de iteraciones y el error máximo de la última iteración.
    """
    filas, columnas = T.shape
    for it in range(1, max_iter + 1):
        ea_max = 0.0
        for j in range(1, filas - 1):            # de abajo hacia arriba
            for i in range(1, columnas - 1):     # de izquierda a derecha
                anterior = T[j, i]
                prom = (T[j, i+1] + T[j, i-1] + T[j+1, i] + T[j-1, i]) / 4  # 29.11
                T[j, i] = lam * prom + (1 - lam) * anterior        # ec. 29.12
                if T[j, i] != 0:
                    ea = abs((T[j, i] - anterior) / T[j, i]) * 100  # ec. 29.13
                    ea_max = max(ea_max, ea)
        if ea_max < es:
            return it, ea_max
    raise RuntimeError("Liebmann no alcanzó el criterio de parada")


def placa(n, T_sup, T_inf, T_izq, T_der):
    """Arreglo de (n+2) x (n+2) con los bordes fijos y ceros en el interior; fila 0 = borde inferior."""
    T = np.zeros((n + 2, n + 2))
    T[-1, 1:-1] = T_sup
    T[0, 1:-1] = T_inf
    T[1:-1, 0] = T_izq
    T[1:-1, -1] = T_der
    return T


if __name__ == "__main__":
    T = placa(3, T_sup=100, T_inf=0, T_izq=75, T_der=50)
    iteraciones, ea = liebmann(T, lam=1.5, es=1.0)
    print(f"Iteraciones: {iteraciones}, error máximo en la última: {ea:.2f} %")
    for j in range(3, 0, -1):
        print("  ".join(f"T{i}{j} = {T[j, i]:8.5f}" for i in range(1, 4)))
