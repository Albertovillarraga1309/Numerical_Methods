# Explícito, implícito y Crank-Nicolson para u_t = u_xx en (0, pi)
# u(0, t) = u(pi, t) = 0, u(x, 0) = sin x   (Burden, ejercicios 5b, 7b y 9b)
import numpy as np


def calor(metodo, m, k, N, f, l):
    """Método 'explicito', 'implicito' o 'cn' con m subintervalos,
    paso k y N pasos. Extremos en cero."""
    h = l / m
    lam = k / h**2
    x = h * np.arange(1, m)
    B = 2 * np.eye(m - 1) - np.eye(m - 1, k=1) - np.eye(m - 1, k=-1)
    I = np.eye(m - 1)
    w = f(x)
    for _ in range(N):
        if metodo == "explicito":
            w = (I - lam * B) @ w
        elif metodo == "implicito":
            w = np.linalg.solve(I + lam * B, w)
        else:
            w = np.linalg.solve(I + lam / 2 * B, (I - lam / 2 * B) @ w)
    return x, w, lam


exacta = lambda x, t: np.exp(-t) * np.sin(x)
for met in ("explicito", "implicito", "cn"):
    x, w, lam = calor(met, 10, 0.05, 10, np.sin, np.pi)
    print(f"{met:10s} lambda = {lam:.4f}")
    for i in (2, 5, 8):
        print(f"   x = {x[i]:.8f}  w = {w[i]:.7f}"
              f"  u = {exacta(x[i], 0.5):.7f}"
              f"  error = {abs(w[i] - exacta(x[i], 0.5)):.2e}")

print("\nExplícito con más pasos (k = 0.05):")
for N in (10, 100, 200, 300):
    x, w, lam = calor("explicito", 10, 0.05, N, np.sin, np.pi)
    print(f"  t = {N * 0.05:5.1f}: max|w| = {np.abs(w).max():.3e}"
          f"   max|u| = {np.exp(-N * 0.05):.3e}")
