# Regresión polinomial de grado m con ecuaciones normales (Chapra, problema 20.37)
import numpy as np


def regresion_polinomial(x, y, m):
    """Coeficientes a0..am, s_y/x y r^2 del polinomio de grado m."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n <= m + 1:
        raise ValueError("Se necesitan más de m+1 puntos")
    # Matriz de las ecuaciones normales: A[i][j] = suma de x^(i+j)
    A = np.array([[np.sum(x**(i + j)) for j in range(m + 1)] for i in range(m + 1)])
    b = np.array([np.sum(x**i * y) for i in range(m + 1)])
    a = np.linalg.solve(A, b)
    yhat = sum(a[k] * x**k for k in range(m + 1))
    sr = np.sum((y - yhat)**2)
    st = np.sum((y - y.mean())**2)
    return a, np.sqrt(sr / (n - (m + 1))), 1 - sr / st


i = [0.25, 0.75, 1.25, 1.5, 2.0]
V = [-0.45, -0.6, 0.70, 1.88, 6.0]
for m in range(1, 4):
    a, syx, r2 = regresion_polinomial(i, V, m)
    p = sum(a[k] * 1.15**k for k in range(m + 1))
    print(f"grado {m}: a = {np.round(a, 4)}")
    print(f"         s_y/x = {syx:.4f}  r2 = {r2:.4f}  V(1.15) = {p:.4f}")
print("grado 4: con 5 puntos el polinomio interpola (n - (m+1) = 0: no hay s_y/x)")
