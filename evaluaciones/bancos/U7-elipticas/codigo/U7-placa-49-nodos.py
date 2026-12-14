# Placa de la figura 29.4 con 49 nodos interiores
# (Chapra, problemas 29.4, 29.5 y 29.15)
import numpy as np

def liebmann(T, lam=1.0, es=1.0, imax=500):
    """Método de Liebmann (Gauss-Seidel con sobrerrelajación) para la
    ecuación de Laplace en una placa rectangular con bordes de Dirichlet
    (Chapra, ecs. 29.11 a 29.13). T: matriz con T[i, j] (i en x, j en y);
    sus bordes traen las temperaturas fijas y el interior, la estimación
    inicial. Recorre por filas de abajo hacia arriba.
    Devuelve la matriz, el número de iteraciones y el error máximo (%)."""
    if not 1 <= lam < 2:
        raise ValueError("el factor de relajación debe cumplir 1 <= lam < 2")
    T = np.array(T, dtype=float)
    nx, ny = T.shape[0] - 1, T.shape[1] - 1
    for it in range(1, imax + 1):
        ea_max = 0.0
        for j in range(1, ny):
            for i in range(1, nx):
                viejo = T[i, j]
                nuevo = (T[i + 1, j] + T[i - 1, j] + T[i, j + 1] + T[i, j - 1]) / 4
                nuevo = lam * nuevo + (1 - lam) * viejo
                T[i, j] = nuevo
                if nuevo != 0:
                    ea_max = max(ea_max, abs((nuevo - viejo) / nuevo) * 100)
        if ea_max < es:
            return T, it, ea_max
    raise RuntimeError("no convergió en imax iteraciones")


def flujos(T, dx, dy, kp):
    """Flujos en los nodos interiores con diferencias centradas
    (Chapra, ecs. 29.14 a 29.18). Devuelve qx, qy, qn y el ángulo
    en grados (0 a 360)."""
    qx = -kp * (T[2:, 1:-1] - T[:-2, 1:-1]) / (2 * dx)
    qy = -kp * (T[1:-1, 2:] - T[1:-1, :-2]) / (2 * dy)
    qn = np.hypot(qx, qy)
    theta = np.degrees(np.arctan2(qy, qx)) % 360
    return qx, qy, qn, theta


def placa(n, abajo, arriba, izq, der):
    """Placa con n x n nodos interiores y temperaturas fijas en los bordes."""
    T = np.zeros((n + 2, n + 2))
    T[:, 0], T[:, -1], T[0, :], T[-1, :] = abajo, arriba, izq, der
    return T


def imprimir(T, d=2):
    """Imprime la placa con la fila superior arriba (solo los nodos interiores)."""
    for j in range(T.shape[1] - 2, 0, -1):
        print("  ".join(f"{T[i, j]:8.{d}f}" for i in range(1, T.shape[0] - 1)))


def resolver_directo(n, abajo, arriba, izq, der, aislado_abajo=False):
    """Arma y resuelve el sistema lineal de la placa (n x n nodos interiores).
    Si aislado_abajo, la fila j = 0 también es incógnita, con T[i,-1] = T[i,1]."""
    j0 = 0 if aislado_abajo else 1
    nodos = [(i, j) for j in range(j0, n + 1) for i in range(1, n + 1)]
    pos = {p: k for k, p in enumerate(nodos)}
    T = placa(n, abajo, arriba, izq, der)
    A = np.zeros((len(nodos), len(nodos))); b = np.zeros(len(nodos))
    for k, (i, j) in enumerate(nodos):
        A[k, k] = 4
        vecinos = [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]
        if j == 0:          # borde aislado: el vecino imaginario es (i, 1)
            vecinos[3] = (i, 1)
        for p in vecinos:
            if p in pos:
                A[k, pos[p]] -= 1
            else:
                b[k] += T[p]
    x = np.linalg.solve(A, b)
    for k, p in enumerate(nodos):
        T[p] = x[k]
    return T

# Problema 29.4: Liebmann (lambda = 1.5, es = 1 %) y solución directa
T, it, ea = liebmann(placa(7, 0, 100, 75, 50), lam=1.5, es=1)
Td = resolver_directo(7, 0, 100, 75, 50)
print(f"Problema 29.4: Liebmann en {it} iteraciones")
print(f"Diferencia máxima con la solución directa: {np.abs(T - Td).max():.3f}")
print("Solución directa en los puntos x, y = 10, 20, 30 cm:")
for j in (6, 4, 2):
    print("  ".join(f"{Td[i, j]:7.3f}" for i in (2, 4, 6)))
T3 = resolver_directo(3, 0, 100, 75, 50)
print("Con 9 nodos (malla de 10 cm):")
for j in (3, 2, 1):
    print("  ".join(f"{T3[i, j]:7.3f}" for i in (1, 2, 3)))

# Problema 29.5: borde inferior aislado
Ta = resolver_directo(7, 0, 100, 75, 50, aislado_abajo=True)
print("\nProblema 29.5 (borde inferior aislado), x = 10, 20, 30 cm;")
print("filas y = 30, 20, 10 y 0 cm:")
for j in (6, 4, 2, 0):
    print("  ".join(f"{Ta[i, j]:7.3f}" for i in (2, 4, 6)))
