"""Unidad 6 · Métodos de Heun (Euler mejorado) y del punto medio para y' = f(x, y).

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Chapra y Canale (2015), sección 25.2: ecuaciones 25.15 a 25.17 y 25.25 a 25.27; figura 25.13.
"""
import numpy as np


def nodos(x0, xf, h):
    """Nodos x_i = x0 + i h; exige que (xf - x0) sea múltiplo de h."""
    n = int(round((xf - x0) / h))
    if abs(x0 + n * h - xf) > 1e-9 * max(1.0, abs(xf)):
        raise ValueError("(xf - x0) debe ser múltiplo de h")
    return x0 + h * np.arange(n + 1)


def heun(f, x0, y0, xf, h, iteraciones=1, es=None):
    """Heun: predictor de Euler y corrector con la pendiente promedio.

    iteraciones = número máximo de veces que se aplica el corrector en cada paso;
    si es (en %) no es None, se detiene antes cuando |ea| <= es (ecuación 25.17).
    """
    x = nodos(x0, xf, h)
    y = np.zeros(len(x))
    y[0] = y0
    for i in range(len(x) - 1):
        k1 = f(x[i], y[i])                      # pendiente al inicio
        yc = y[i] + k1 * h                      # predictor (Euler), ec. 25.15
        for _ in range(iteraciones):
            anterior = yc
            k2 = f(x[i + 1], yc)                # pendiente al final
            yc = y[i] + (k1 + k2) / 2 * h       # corrector, ec. 25.16
            if es is not None and abs((yc - anterior) / yc) * 100 <= es:
                break
        y[i + 1] = yc
    return x, y


def punto_medio(f, x0, y0, xf, h):
    """Punto medio: Euler hasta x_i + h/2 y pendiente de ese punto (ecs. 25.25 a 25.27)."""
    x = nodos(x0, xf, h)
    y = np.zeros(len(x))
    y[0] = y0
    for i in range(len(x) - 1):
        k1 = f(x[i], y[i])
        y_medio = y[i] + k1 * h / 2             # ec. 25.25
        k2 = f(x[i] + h / 2, y_medio)           # pendiente en el punto medio, ec. 25.26
        y[i + 1] = y[i] + k2 * h                # ec. 25.27
    return x, y


# ----- Ejemplo 25.5: y' = 4 e^{0.8x} - 0.5 y, y(0) = 2 -----
def f(x, y):
    return 4 * np.exp(0.8 * x) - 0.5 * y


def y_exacta(x):
    return 4 / 1.3 * (np.exp(0.8 * x) - np.exp(-0.5 * x)) + 2 * np.exp(-0.5 * x)


if __name__ == "__main__":
    # Iteraciones del corrector en el primer paso (h = 1)
    k1 = f(0, 2)
    yc = 2 + k1 * 1
    print(f"Pendiente inicial k1 = {k1:.6f};  predictor y1^0 = {yc:.6f}")
    for j in range(1, 16):
        yc = 2 + (k1 + f(1, yc)) / 2 * 1
        if j <= 4 or j == 15:
            et = abs((y_exacta(1) - yc) / y_exacta(1)) * 100
            print(f"  corrector {j:2d}: y1 = {yc:.6f}   |et| = {et:5.2f} %")
    print("\n x   y verdadero    Heun 1 it.  |et| %    Heun 15 it.  |et| %   Punto medio  |et| %")
    x, y1 = heun(f, 0, 2, 4, 1, iteraciones=1)
    _, y15 = heun(f, 0, 2, 4, 1, iteraciones=15)
    _, ym = punto_medio(f, 0, 2, 4, 1)
    yv = y_exacta(x)
    for i in range(len(x)):
        e = lambda a: abs((yv[i] - a[i]) / yv[i]) * 100
        print(f"{x[i]:2.0f}  {yv[i]:11.7f}  {y1[i]:11.7f}  {e(y1):6.2f}  {y15[i]:11.7f}  {e(y15):6.2f}"
              f"  {ym[i]:11.7f}  {e(ym):6.2f}")
