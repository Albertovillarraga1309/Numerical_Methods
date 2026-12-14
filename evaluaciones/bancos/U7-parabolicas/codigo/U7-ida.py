# Método implícito de dirección alternante (IDA) para una placa calentada
# (Chapra, problema 30.12; ejemplo 30.5)
import numpy as np


def thomas(a, b, c, r):
    """Sistema tridiagonal con diagonales constantes a (sub), b (diag), c (super)."""
    n = len(r)
    f = np.full(n, float(b)); r = np.array(r, float); e = np.zeros(n)
    for i in range(1, n):
        e[i] = a / f[i - 1]
        f[i] -= e[i] * c
        r[i] -= e[i] * r[i - 1]
    x = np.zeros(n)
    x[-1] = r[-1] / f[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (r[i] - c * x[i + 1]) / f[i]
    return x


def ida(n, abajo, arriba, izq, der, k, dx, dt, tf, recientes=False):
    """Placa cuadrada con n x n nodos interiores y bordes a temperatura fija.
    T[i, j]: i en x (columnas), j en y (filas). Inicialmente a 0."""
    lam = k * dt / dx**2
    T = np.zeros((n + 2, n + 2))
    T[:, 0], T[:, -1], T[0, 1:-1], T[-1, 1:-1] = abajo, arriba, izq, der
    for _ in range(round(tf / dt)):
        H = T.copy()                          # primer medio paso: y implícita
        for i in range(1, n + 1):
            vec = H[i - 1, 1:-1] if recientes else T[i - 1, 1:-1]
            r = lam * vec + 2 * (1 - lam) * T[i, 1:-1] + lam * T[i + 1, 1:-1]
            r[0] += lam * T[i, 0]; r[-1] += lam * T[i, -1]
            H[i, 1:-1] = thomas(-lam, 2 * (1 + lam), -lam, r)
        N = H.copy()                          # segundo medio paso: x implícita
        for j in range(1, n + 1):
            vec = N[1:-1, j - 1] if recientes else H[1:-1, j - 1]
            r = lam * vec + 2 * (1 - lam) * H[1:-1, j] + lam * H[1:-1, j + 1]
            r[0] += lam * H[0, j]; r[-1] += lam * H[-1, j]
            N[1:-1, j] = thomas(-lam, 2 * (1 + lam), -lam, r)
        T = N
    return T


def mostrar(T):
    """Nodos interiores, fila superior primero (como la figura 30.12)."""
    for fila in T[1:-1, 1:-1].T[::-1]:
        print("   " + "  ".join(f"{v:7.2f}" for v in fila))


placa = dict(n=3, abajo=0, arriba=100, izq=75, der=50, k=0.835, dx=10, dt=10)
for recientes, nombre in [(True, "como en el libro (valores recientes)"),
                          (False, "IDA estándar (ecs. 30.20 y 30.22)")]:
    print(nombre)
    for tf in (100, 200, 300):
        print(f" t = {tf} s")
        mostrar(ida(**placa, tf=tf, recientes=recientes))
print("t = 3000 s (estado estacionario)")
mostrar(ida(**placa, tf=3000))
