"""Unidad 5 · Integración numérica · Datos con espaciamiento desigual.

trapecio_desigual: ecuación 21.22 (figura 21.15a de Chapra).
integral_mixta: Simpson 1/3 o 3/8 donde los segmentos consecutivos son iguales y trapecio en
los demás (idea de la figura 21.15b). Ejemplos: Chapra y Canale (2015), ejemplos 21.7 y 21.8.
"""
import numpy as np
from simpson import simpson13, simpson38


def trapecio_desigual(x, y):
    return sum((x[i+1] - x[i]) * (y[i] + y[i+1]) / 2 for i in range(len(x) - 1))


def integral_mixta(x, y, tol=1e-9, detalle=False):
    """Agrupa segmentos consecutivos de igual ancho y aplica la mejor regla a cada grupo."""
    h = np.diff(x)
    I, i, n = 0.0, 0, len(h)
    while i < n:
        k = 1                                  # cuántos segmentos iguales siguen desde i
        while i + k < n and abs(h[i + k] - h[i]) < tol:
            k += 1
        while k > 0:                           # repartir el grupo: 1/3 mientras sea posible
            if k == 1:
                parte, regla, usa = (y[i] + y[i+1]) * h[i] / 2, "trapecio", 1
            elif k == 3:
                parte, regla, usa = simpson38(*y[i:i+4], h[i]), "Simpson 3/8", 3
            else:
                parte, regla, usa = simpson13(*y[i:i+3], h[i]), "Simpson 1/3", 2
            if detalle:
                print(f"  [{x[i]:.2f}, {x[i+usa]:.2f}]  {regla:12s} {parte:.7f}")
            I, i, k = I + parte, i + usa, k - usa
    return I


if __name__ == "__main__":
    x = np.array([0, 0.12, 0.22, 0.32, 0.36, 0.40, 0.44, 0.54, 0.64, 0.70, 0.80])
    y = np.array([0.200000, 1.309729, 1.305241, 1.743393, 2.074903, 2.456000,
                  2.842985, 3.507297, 3.181929, 2.363000, 0.232000])
    exacto = 1.640533
    I = trapecio_desigual(x, y)
    print(f"Trapecio (ec. 21.22): I = {I:.6f}, et = {100*(exacto - I)/exacto:.1f} %")
    print("Reglas combinadas:")
    I = integral_mixta(x, y, detalle=True)
    print(f"Total: I = {I:.6f}, et = {100*(exacto - I)/exacto:.1f} %")
