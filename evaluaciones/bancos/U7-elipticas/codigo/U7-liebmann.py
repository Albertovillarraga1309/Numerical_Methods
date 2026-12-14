# Método de Liebmann y flujos de calor (Chapra, problemas 29.13 y 29.14)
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


# Prueba: ejemplos 29.1 y 29.2 (bordes 100, 0, 75 y 50 °C; lambda = 1.5; es = 1 %)
T, it, ea = liebmann(placa(3, 0, 100, 75, 50), lam=1.5, es=1)
print(f"Ejemplo 29.1: {it} iteraciones, error máximo {ea:.2f} %")
imprimir(T, 5)
qx, qy, qn, th = flujos(T, 10, 10, 0.49)
print(f"Ejemplo 29.2, nodo (1,1): qx = {qx[0, 0]:.3f}  qy = {qy[0, 0]:.3f}  "
      f"qn = {qn[0, 0]:.3f}  theta = {th[0, 0]:.2f} grados")

# Problemas 29.2 y 29.3: borde superior 120 °C, izquierdo 60 °C; lambda = 1.2
T, it, ea = liebmann(placa(3, 0, 120, 60, 50), lam=1.2, es=1)
print(f"\nProblema 29.2: {it} iteraciones, error máximo {ea:.2f} %")
imprimir(T, 4)
qx, qy, qn, th = flujos(T, 10, 10, 0.49)
print("Problema 29.3: qn (cal/cm2/s) y theta (grados)")
for j in range(2, -1, -1):
    print("  ".join(f"{qn[i, j]:6.3f} ({th[i, j]:5.1f})" for i in range(3)))
