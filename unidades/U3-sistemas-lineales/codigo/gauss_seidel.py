"""Unidad 3 · Sistemas lineales · Método de Gauss-Seidel con relajación.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Sigue la figura 11.6 de Chapra y Canale (2015). Ejemplo: ejemplo 11.3.
"""
import numpy as np


def gauss_seidel(A, b, x0=None, es=1e-6, max_iter=100, w=1.0):
    """Gauss-Seidel: cada x_i nuevo se usa de inmediato en las ecuaciones siguientes.
    w: factor de relajación (w = 1: Gauss-Seidel; 1 < w < 2: sobrerrelajación, SOR).
    Devuelve (x, iteraciones, historial)."""
    A, b = np.asarray(A, float), np.asarray(b, float)
    n = len(b)
    x = np.zeros(n) if x0 is None else np.asarray(x0, float).copy()
    historial = [x.copy()]
    for k in range(1, max_iter + 1):
        ea = 0.0
        for i in range(n):
            anterior = x[i]
            suma = A[i, :i] @ x[:i] + A[i, i + 1:] @ x[i + 1:]   # x[:i] ya son nuevos
            x[i] = w * (b[i] - suma) / A[i, i] + (1 - w) * anterior
            if x[i] != 0:
                ea = max(ea, abs((x[i] - anterior) / x[i]) * 100)
        historial.append(x.copy())
        if ea < es:
            return x, k, historial
    return x, max_iter, historial


if __name__ == "__main__":
    A = [[3, -0.1, -0.2], [0.1, 7, -0.3], [0.3, -0.2, 10]]
    b = [7.85, -19.3, 71.4]
    x, it, hist = gauss_seidel(A, b, es=1e-5)
    verdadero = np.array([3, -2.5, 7])
    print(" k        x1          x2          x3      max ε_t (%)")
    for k, xk in enumerate(hist[:6]):
        et = np.max(np.abs((verdadero - xk) / verdadero)) * 100
        print(f"{k:2d}  {xk[0]:10.6f}  {xk[1]:10.6f}  {xk[2]:10.6f}  {et:10.4f}")
    print(f"Gauss-Seidel: {it} iteraciones para ε_a < 1e-5 %: x = {np.round(x, 6)}")
