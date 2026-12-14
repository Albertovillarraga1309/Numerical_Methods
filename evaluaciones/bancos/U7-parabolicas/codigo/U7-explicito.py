# Método explícito para la ecuación de calor en una barra
# (Chapra, problemas 30.8 y 30.9)
import numpy as np


def explicito(L, dx, dt, tf, k, T0, izq, der):
    """Resuelve dT/dt = k d2T/dx2 con el método explícito (ec. 30.5).
    T0: temperatura inicial (número o arreglo con los n+1 nodos).
    izq, der: ("D", T) temperatura fija o ("N", dT/dx) derivada fija.
    Devuelve x, la lista de tiempos y la lista de perfiles."""
    n = round(L / dx)
    lam = k * dt / dx**2
    if lam > 0.5:
        raise ValueError(f"lambda = {lam:.4f} > 1/2: el método es inestable")
    x = np.linspace(0, L, n + 1)
    T = np.full(n + 1, T0, dtype=float)
    if izq[0] == "D":
        T[0] = izq[1]
    if der[0] == "D":
        T[-1] = der[1]
    tiempos, perfiles = [0.0], [T.copy()]
    for paso in range(round(tf / dt)):
        Tn = T.copy()
        Tn[1:-1] = T[1:-1] + lam * (T[2:] - 2 * T[1:-1] + T[:-2])
        if izq[0] == "N":   # nodo imaginario T[-1] = T[1] - 2 dx (dT/dx)
            Tn[0] = T[0] + lam * (2 * T[1] - 2 * T[0] - 2 * dx * izq[1])
        if der[0] == "N":   # nodo imaginario T[n+1] = T[n-1] + 2 dx (dT/dx)
            Tn[-1] = T[-1] + lam * (2 * T[-2] - 2 * T[-1] + 2 * dx * der[1])
        T = Tn
        tiempos.append((paso + 1) * dt)
        perfiles.append(T.copy())
    return x, tiempos, perfiles


k = 0.835                      # aluminio, cm^2/s
print("Ejemplo 30.1: T(0) = 100, T(10) = 50, inicial 0, dt = 0.1")
x, t, P = explicito(10, 2, 0.1, 0.2, k, 0.0, ("D", 100), ("D", 50))
for j in (1, 2):
    print(f"t = {t[j]:.1f} s:", np.round(P[j][1:-1], 6))

print("\nProblema 30.2: dT/dx(0) = 1, dT/dx(10) = 0, inicial 50")
x, t, P = explicito(10, 2, 0.1, 30, k, 50.0, ("N", 1), ("N", 0))
print("   t      T(0)     T(4)     T(10)   media")
for j in (0, 100, 200, 300):
    media = np.trapezoid(P[j], x) / 10
    print(f"{t[j]:5.1f} {P[j][0]:8.4f} {P[j][2]:8.4f} {P[j][-1]:8.4f}"
          f" {media:8.4f}")

try:
    explicito(10, 2, 3.0, 30, k, 0.0, ("D", 100), ("D", 50))
except ValueError as e:
    print("\nCon dt = 3 s:", e)
