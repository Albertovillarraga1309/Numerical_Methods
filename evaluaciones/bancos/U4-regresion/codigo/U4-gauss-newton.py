# Regresión no lineal con Gauss-Newton: y = a x exp(b x)
# (Chapra, problemas 17.11 y 17.31)
import numpy as np

x = np.array([0.1, 0.2, 0.4, 0.6, 0.9, 1.3, 1.5, 1.7, 1.8])
y = np.array([0.75, 1.25, 1.45, 1.25, 0.85, 0.55, 0.35, 0.28, 0.18])

# 1) Linealización (17.11): ln(y/x) = ln a + b x
b_lin, ln_a = np.polyfit(x, np.log(y / x), 1)
a_lin = np.exp(ln_a)
sr = np.sum((y - a_lin * x * np.exp(b_lin * x))**2)
print(f"Linealizado:  a = {a_lin:.4f}  b = {b_lin:.4f}  Sr = {sr:.5f}")


def gauss_newton(a, b, tol=1e-8, imax=50):
    for k in range(1, imax + 1):
        f = a * x * np.exp(b * x)
        # Jacobiano: derivadas parciales de f con respecto a a y b
        J = np.column_stack([x * np.exp(b * x), a * x**2 * np.exp(b * x)])
        delta = np.linalg.solve(J.T @ J, J.T @ (y - f))
        a, b = a + delta[0], b + delta[1]
        if np.max(np.abs(delta / np.array([a, b]))) < tol:
            return a, b, k
    raise RuntimeError("Gauss-Newton no convergió")


a, b, k = gauss_newton(a_lin, b_lin)    # se parte del resultado linealizado
sr = np.sum((y - a * x * np.exp(b * x))**2)
print(f"Gauss-Newton: a = {a:.4f}  b = {b:.4f}  Sr = {sr:.5f}  ({k} iteraciones)")
