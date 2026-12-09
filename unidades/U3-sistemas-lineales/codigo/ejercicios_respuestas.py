"""Unidad 3 · Sistemas lineales · Respuestas de los ejercicios propuestos (capítulo 6 de la guía).

Ejecutar:  python ejercicios_respuestas.py
Usa las funciones de los programas de la unidad.
"""
import numpy as np

from cramer import cramer
from gauss_pivoteo import gauss_pivoteo
from lu_doolittle import lu_doolittle, lu_resolver
from inversa_lu import inversa
from thomas import thomas
from cholesky import cholesky
from jacobi import jacobi
from gauss_seidel import gauss_seidel
from normas_condicion import norma_inf, cond_inf

np.set_printoptions(precision=6, suppress=True)


def titulo(texto):
    print("\n" + texto)


def redondear(v, k):
    """Redondea v a k cifras significativas."""
    return float(f"{v:.{k - 1}e}")


# E1. Método gráfico, determinante y Cramer
titulo("E1")
A2 = np.array([[2.0, -1.0], [1.0, 3.0]])
b2 = np.array([1.0, 11.0])
print("   2x2: D =", np.linalg.det(A2).round(6), " x =", np.linalg.solve(A2, b2))
print("   pendientes:", 2.0, -1 / 3)
A = np.array([[4.0, -1, 1], [2, 5, -2], [1, -2, 6]])
b = np.array([5.0, 6, 15])
x, D = cramer(A.tolist(), b.tolist())
print("   3x3: D =", D, " x =", x)
for j in range(3):
    Aj = A.copy()
    Aj[:, j] = b
    print(f"   D{j + 1} =", round(np.linalg.det(Aj), 6))

# E2. Circuito de tres mallas (Electrónica)
titulo("E2")
R1, R2, R3, R4, R5, V1, V2 = 2.0, 4.0, 6.0, 3.0, 5.0, 12.0, 6.0
A = np.array([[R1 + R2, -R2, 0], [-R2, R2 + R3 + R4, -R4], [0, -R4, R4 + R5]])
b = np.array([V1, 0, -V2])
i = np.linalg.solve(A, b)
print("   [A] =\n", A, "\n   i =", i)
print("   corriente en R2 (i1 - i2) =", round(i[0] - i[1], 6), " en R4 (i2 - i3) =", round(i[1] - i[2], 6))
print("   potencia entregada por V1 =", round(V1 * i[0], 6), " W")

# E3. Eliminación de Gauss simple a mano
titulo("E3")
A = np.array([[2.0, 4, -2], [4, 9, -3], [-2, -3, 7]])
b = np.array([-6.0, -11, 15])
L, U = lu_doolittle(A)
print("   factores:", L[1, 0], L[2, 0], L[2, 1])
print("   [U] =\n", U)
d = np.linalg.solve(L, b)
print("   {d} =", d, "  x =", lu_resolver(L, U, b), "  det =", np.prod(np.diag(U)))

# E4. Pivoteo con pocas cifras
titulo("E4: 0.0004 x1 + 2 x2 = 1.3336 ; x1 + x2 = 1")
x1v = 0.3332 / 0.9998
x2v = 1 - x1v
print(f"   verdaderos: x1 = {x1v:.9f}, x2 = {x2v:.9f}")
print("   x2 exacto por eliminación sin pivoteo:", (1 - 1.3336 / 0.0004) / (1 - 2 / 0.0004))
for k in range(3, 8):
    x2 = redondear(x2v, k)
    x1_sin = (1.3336 - 2 * x2) / 0.0004
    x1_con = 1 - x2
    print(f"   k={k}: x2 = {x2:<10.{k}g} sin pivoteo x1 = {x1_sin:12.6f} ({abs(x1_sin - x1v) / x1v * 100:8.3g} %)"
          f"  con pivoteo x1 = {x1_con:.6f} ({abs(x1_con - x1v) / x1v * 100:.2g} %)")

# E5. Trayectoria de una articulación (Mecatrónica)
titulo("E5: theta(t) = a0 + a1 t + a2 t^2 + a3 t^3 + a4 t^4")
A = np.array([[1.0, 0, 0, 0, 0],       # theta(0) = 0
              [0, 1, 0, 0, 0],         # theta'(0) = 0
              [1, 1, 1, 1, 1],         # theta(1) = 30
              [1, 2, 4, 8, 16],        # theta(2) = 90
              [0, 1, 4, 12, 32]])      # theta'(2) = 0
b = np.array([0.0, 0, 30, 90, 0])
a, det, inter = gauss_pivoteo(A, b)
print("   a =", a, " det =", round(det, 6), " intercambios =", inter)
th = lambda t: np.polyval(a[::-1], t)
dth = lambda t: np.polyval((a[1:] * np.arange(1, 5))[::-1], t)
print("   theta(0.5) =", round(th(0.5), 6), " theta(1.5) =", round(th(1.5), 6))
tt = np.linspace(0, 2, 200001)
k = np.argmax(dth(tt))
print(f"   velocidad máxima = {dth(tt)[k]:.4f} grados/s en t = {tt[k]:.4f} s")

# E6. LU con dos lados derechos
titulo("E6")
A = np.array([[2.0, 4, -2], [4, 9, -3], [-2, -3, 7]])
L, U = lu_doolittle(A)
print("   [L] =\n", L)
for b in (np.array([-6.0, -11, 15]), np.array([2.0, 8, 10])):
    d = np.linalg.solve(L, b)
    print("   b =", b, " d =", d, " x =", lu_resolver(L, U, b))

# E7. Modelo insumo-producto (Sistemas)
titulo("E7: (I - C) x = d")
C = np.array([[0.1, 0.2, 0.1], [0.3, 0.1, 0.2], [0.2, 0.3, 0.1]])
d = np.array([100.0, 80, 60])
M = np.eye(3) - C
Minv = inversa(M)
print("   (I - C)^-1 =\n", Minv)
print("   x =", Minv @ d, "  verificación:", np.linalg.solve(M, d))
print("   +10 en d3 cambia x en", 10 * Minv[:, 2])

# E8. Thomas y Cholesky
titulo("E8a: varilla, 5 nodos internos")
n = 5
e = -np.ones(n)
f = 2.1 * np.ones(n)
g = -np.ones(n)
r = 2.5 * np.ones(n)
r[0] += 20
r[-1] += 100
T = thomas(e, f, g, r)
print("   T =", T)
Afull = np.diag(f) + np.diag(-np.ones(n - 1), 1) + np.diag(-np.ones(n - 1), -1)
print("   verificación:", np.linalg.solve(Afull, r))
titulo("E8b: Cholesky")
A = np.array([[4.0, 2, -2], [2, 5, 1], [-2, 1, 11]])
Lc = cholesky(A)
print("   [L] =\n", Lc)
b = np.array([8.0, 4, 2])
y = np.linalg.solve(Lc, b)
print("   y =", y, " x =", np.linalg.solve(Lc.T, y), " verif.:", np.linalg.solve(A, b))

# E9. Jacobi y Gauss-Seidel a mano
titulo("E9")
A = np.array([[8.0, -1, 2], [1, -6, 2], [-1, 2, 5]])
b = np.array([4.0, -13, -2])
print("   solución:", np.linalg.solve(A, b))
xj, kj, hj = jacobi(A, b, es=1e-4)
xg, kg, hg = gauss_seidel(A, b, es=1e-4)
for k in range(1, 4):
    print(f"   it {k}: Jacobi {hj[k]}  Gauss-Seidel {hg[k]}")
print(f"   es = 1e-4 %: Jacobi {kj} iteraciones, Gauss-Seidel {kg}")
D = np.diag(np.diag(A))
TJ = -np.linalg.solve(D, A - D)
TG = -np.linalg.solve(np.tril(A), np.triu(A, 1))
print("   rho_J =", round(max(abs(np.linalg.eigvals(TJ))), 4), " rho_GS =", round(max(abs(np.linalg.eigvals(TG))), 4))

# E10. Red en escalera (Electrónica)
titulo("E10: red en escalera de 20 nodos")
n, a = 20, 0.1                       # a = R / Rs
A = np.diag((2 + a) * np.ones(n)) - np.diag(np.ones(n - 1), 1) - np.diag(np.ones(n - 1), -1)
A[-1, -1] = 1 + a                    # último nodo: sin resistencia en serie a la derecha
b = np.zeros(n)
b[0] = 10.0                          # fuente de 10 V a la izquierda del nodo 1
V = np.linalg.solve(A, b)
print("   V1 =", round(V[0], 6), " V20 =", round(V[-1], 6), " corriente de la fuente (mA, R = 1 kOhm) =",
      round((10 - V[0]) / 1.0, 6))
with np.errstate(divide="ignore", invalid="ignore"):  # al inicio hay nodos con V = 0
    x, kj, _ = jacobi(A, b, es=1e-5, max_iter=10000)
print("   Jacobi:", kj, "iteraciones, error máx.", f"{np.max(np.abs(x - V)):.1e}")
for w in (1.0, 1.5):
    x, k, _ = gauss_seidel(A, b, es=1e-5, max_iter=10000, w=w)
    print(f"   w = {w}: {k} iteraciones, error máx. {np.max(np.abs(x - V)):.1e}")
ws = np.arange(1.0, 1.96, 0.01)
its = [gauss_seidel(A, b, es=1e-5, max_iter=10000, w=w)[1] for w in ws]
k = int(np.argmin(its))
print(f"   mejor w en la malla de 0.01: {ws[k]:.2f} con {its[k]} iteraciones")
D = np.diag(np.diag(A))
print("   rho_J =", round(max(abs(np.linalg.eigvals(-np.linalg.solve(D, A - D)))), 4))

# E11. Condición de un sistema 2x2
titulo("E11")
A = np.array([[1.0, 1.0], [1.0, 1.001]])
b = np.array([2.0, 2.001])
x = np.linalg.solve(A, b)
Ap = np.array([[1.0, 1.0], [1.0, 1.002]])
xp = np.linalg.solve(Ap, b)
print("   x =", x, " perturbado x =", xp)
print("   A^-1 =\n", np.linalg.inv(A))
print("   ||A|| =", norma_inf(A), " ||A^-1|| =", round(norma_inf(np.linalg.inv(A)), 6), " Cond =", round(cond_inf(A), 4))
dA = 0.001 / norma_inf(A)
print("   ||dA||/||A|| =", round(dA, 7), " cota =", round(cond_inf(A) * dA, 4),
      " real =", round(np.max(np.abs(xp - x)) / np.max(np.abs(xp)), 4))
print("   D =", round(np.linalg.det(A), 6), " cifras perdidas ~", round(np.log10(cond_inf(A)), 2))

# E12. Vandermonde con años (Sistemas)
titulo("E12: interpolación por años")
anios = np.arange(2015, 2021, dtype=float)
y = np.array([12.0, 15, 21, 30, 44, 63])
for nombre, t in (("t = año", anios), ("t = año - 2015", anios - 2015), ("t = (año - 2017.5)/2.5", (anios - 2017.5) / 2.5)):
    V = np.vander(t, increasing=True)
    c = np.linalg.solve(V, y)
    t21 = {"t = año": 2021.0, "t = año - 2015": 6.0, "t = (año - 2017.5)/2.5": 3.5 / 2.5}[nombre]
    p21 = np.polyval(c[::-1], t21)
    res = np.max(np.abs(V @ c - y))
    print(f"   {nombre:24s} Cond_inf = {np.linalg.cond(V, np.inf):.2e}  p(2021) = {p21:.4f}  residuo = {res:.1e}")
