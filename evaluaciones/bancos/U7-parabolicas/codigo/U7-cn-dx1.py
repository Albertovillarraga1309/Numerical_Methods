# Crank-Nicolson con dx = 1 cm (Chapra, problema 30.5)
import numpy as np


def crank_nicolson(L, dx, dt, tf, k, Ta, Tb):
    n = round(L / dx) - 1
    lam = k * dt / dx**2
    B = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)   # tridiag(-1, 2, -1)
    A = 2 * np.eye(n) + lam * B               # lado izquierdo
    C = 2 * np.eye(n) - lam * B               # lado derecho
    b = np.zeros(n); b[0], b[-1] = Ta, Tb
    T = np.zeros(n)
    res = {}
    for paso in range(1, round(tf / dt) + 1):
        T = np.linalg.solve(A, C @ T + 2 * lam * b)
        res[round(paso * dt, 10)] = T.copy()
    return np.linspace(dx, L - dx, n), res


def analitica(x, t, L=10, k=0.835, Ta=100, Tb=50, nt=100):
    """Ec. 30.17 aplicada dos veces (superposición)."""
    s = Ta * (1 - x / L) + Tb * x / L
    for m in range(1, nt + 1):
        e = np.exp(-(m * np.pi) ** 2 * k * t / L**2)
        s += 2 / (m * np.pi) * (-1) ** m * e * (
            Tb * np.sin(m * np.pi * x / L) + Ta * np.sin(m * np.pi * (L - x) / L))
    return s


for dx in (2, 1):
    x, R = crank_nicolson(10, dx, 0.1, 10, 0.835, 100, 50)
    i = round(2 / dx) - 1                       # nodo x = 2 cm
    print(f"dx = {dx} cm: T(2, 0.1) = {R[0.1][i]:.4f}   "
          f"T(2, 0.2) = {R[0.2][i]:.4f}   T(2, 10) = {R[10.0][i]:.4f}")
print(f"Analítica:  T(2, 10) = {analitica(2, 10):.4f}")
x, R = crank_nicolson(10, 1, 0.1, 10, 0.835, 100, 50)
print("\nt = 10 s, dx = 1 cm")
print("  x    numérica   analítica")
for xi, Ti in zip(x, R[10.0]):
    print(f"{xi:4.0f} {Ti:10.4f} {analitica(xi, 10):10.4f}")
