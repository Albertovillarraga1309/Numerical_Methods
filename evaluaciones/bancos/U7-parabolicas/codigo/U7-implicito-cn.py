# Métodos implícito simple y de Crank-Nicolson para la ecuación de calor
# (Chapra, problemas 30.10 y 30.11)
import numpy as np


def thomas(e, f, g, r):
    """Sistema tridiagonal: e subdiagonal, f diagonal, g superdiagonal."""
    n = len(f)
    f = np.array(f, float); r = np.array(r, float); e = np.array(e, float)
    for i in range(1, n):                 # descomposición y sustitución
        e[i] = e[i] / f[i - 1]
        f[i] = f[i] - e[i] * g[i - 1]
        r[i] = r[i] - e[i] * r[i - 1]
    x = np.zeros(n)
    x[-1] = r[-1] / f[-1]
    for i in range(n - 2, -1, -1):        # sustitución hacia atrás
        x[i] = (r[i] - g[i] * x[i + 1]) / f[i]
    return x


def calor(metodo, L, dx, dt, pasos, k, T0, Ta, Tb):
    """metodo: "implicito" (ecs. 30.8-30.11) o "cn" (ecs. 30.14-30.16).
    Extremos fijos T(0) = Ta y T(L) = Tb. Devuelve los perfiles interiores."""
    n = round(L / dx) - 1                 # nodos interiores
    lam = k * dt / dx**2
    T = np.full(n, T0, dtype=float)
    if metodo == "implicito":
        d, o = 1 + 2 * lam, -lam
    else:
        d, o = 2 * (1 + lam), -lam
    e = np.full(n, o); g = np.full(n, o); f = np.full(n, d)
    perfiles = [T.copy()]
    for _ in range(pasos):
        if metodo == "implicito":
            r = T.copy()
            r[0] += lam * Ta; r[-1] += lam * Tb
        else:
            Tc = np.concatenate(([Ta], T, [Tb]))
            r = lam * Tc[:-2] + 2 * (1 - lam) * Tc[1:-1] + lam * Tc[2:]
            r[0] += lam * Ta; r[-1] += lam * Tb
        T = thomas(e, f, g, r)
        perfiles.append(T.copy())
    return perfiles


for met, nombre in [("implicito", "Implícito (ejemplo 30.2)"),
                    ("cn", "Crank-Nicolson (ejemplo 30.3)")]:
    P = calor(met, 10, 2, 0.1, 2, 0.835, 0.0, 100, 50)
    print(nombre)
    for j in (1, 2):
        print(f"  t = {0.1 * j:.1f} s:", np.round(P[j], 4))
P = calor("cn", 10, 2, 0.1, 100, 0.835, 0.0, 100, 50)
print(f"Crank-Nicolson, T(2, 10) = {P[-1][0]:.4f}  (analítico 64.8018)")
