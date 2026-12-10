"""Unidad 7 · EDP · Placa con una esquina redondeada (frontera irregular de Dirichlet).

Ejemplo: Chapra y Canale (2015), ejemplo 29.4 y figura 29.9. El nodo (1,1) está a una distancia
alfa1*dx de la frontera circular por la izquierda y beta1*dy por abajo; se usa la ecuación 29.24.
Bordes: superior 100 °C, izquierdo 75 °C, derecho 50 °C, inferior y esquina redondeada 75 °C.
"""
import numpy as np

from laplace_directo import sistema_laplace


def coeficientes_irregular(a1, a2, b1, b2):
    """Pesos de los vecinos izq., der., inf. y sup. en la ec. 29.24 (dx = dy)."""
    w_izq = 2 / (a1 * (a1 + a2))
    w_der = 2 / (a2 * (a1 + a2))
    w_inf = 2 / (b1 * (b1 + b2))
    w_sup = 2 / (b2 * (b1 + b2))
    return w_izq, w_der, w_inf, w_sup


if __name__ == "__main__":
    a1 = b1 = 0.732                  # distancia a la frontera curva, en fracciones de dx
    a2 = b2 = 1.0
    w_izq, w_der, w_inf, w_sup = coeficientes_irregular(a1, a2, b1, b2)
    suma = w_izq + w_der + w_inf + w_sup
    print(f"Pesos: izq = {w_izq:.6f}, der = {w_der:.6f}, inf = {w_inf:.6f}, sup = {w_sup:.6f}")
    # se escala la ecuación para que el nodo (1,1) tenga coeficiente 4, como en el libro
    e = 4 / suma
    print(f"Nodo (1,1): 4 T11 - {e * w_der:.4f} T21 - {e * w_sup:.4f} T12 = "
          f"{e * w_izq:.4f} T01 + {e * w_inf:.4f} T10")

    A, b = sistema_laplace(T_sup=100, T_inf=75, T_izq=75, T_der=50, n=3)
    A[0, 1] = -e * w_der             # vecino derecho T21
    A[0, 3] = -e * w_sup             # vecino superior T12
    b[0] = e * w_izq * 75 + e * w_inf * 75   # T01 y T10 están sobre la frontera curva (75 °C)
    T = np.linalg.solve(A, b).reshape(3, 3)
    print(f"b[0] = {b[0]:.1f}")
    for j in range(3, 0, -1):
        print("  ".join(f"T{i}{j} = {T[j - 1, i - 1]:6.2f}" for i in range(1, 4)))
