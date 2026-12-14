# Ecuación de calor adimensional con Crank-Nicolson y paso de tiempo
# creciente (Chapra, problema 30.13)
#   u_t = u_xx, 0 < x < 1;  u(0, t) = 0, u(1, t) = 1;  u(x, 0) = 0
import numpy as np


def serie(x, t, nt=200):
    """Solución exacta (ec. 30.17 con L = 1, k = 1 y T = 1)."""
    s = x.copy()
    for n in range(1, nt + 1):
        s += (2 / (n * np.pi) * (-1) ** n * np.sin(n * np.pi * x)
              * np.exp(-(n * np.pi) ** 2 * t))
    return s


def crank_nicolson(dx, dt0, factor, tf):
    n = round(1 / dx) - 1
    x = np.linspace(dx, 1 - dx, n)
    B = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    b = np.zeros(n); b[-1] = 1.0             # u(1) = 1
    u = np.zeros(n); t = 0.0; dt = dt0
    historia = [(t, dt, u.copy())]
    while t < tf - 1e-12:
        dt = min(dt, tf - t)
        lam = dt / dx**2
        u = np.linalg.solve(2 * np.eye(n) + lam * B,
                            (2 * np.eye(n) - lam * B) @ u + 2 * lam * b)
        t += dt
        historia.append((t, dt, u.copy()))
        dt *= factor                          # aumenta dt un 10 %
    return x, historia


x, H = crank_nicolson(0.05, 1e-3, 1.1, 1.0)
print(f"{len(H) - 1} pasos hasta t = 1 (dt final = {H[-1][1]:.4f})")
print("   t        dt     u(0.5)   exacta   error máx.")
for t, dt, u in H[::6] + [H[-1]]:
    ue = serie(x, t) if t > 0 else np.zeros_like(x)
    e = np.abs(u - ue).max()
    print(f"{t:7.4f} {dt:8.5f} {u[9]:8.5f} {ue[9]:8.5f} {e:9.2e}")

x, H2 = crank_nicolson(0.05, 1e-3, 1.0, 1.0)
print(f"\nCon dt fijo = 0.001: {len(H2) - 1} pasos,"
      f" error máx. en t = 1: {np.abs(H2[-1][2] - serie(x, 1.0)).max():.2e}")
