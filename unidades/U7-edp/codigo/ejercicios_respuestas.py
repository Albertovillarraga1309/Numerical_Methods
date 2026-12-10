"""Unidad 7 · EDP · Respuestas de los ejercicios propuestos (capítulo 4 de la guía).

Ejecutar:  python ejercicios_respuestas.py
Usa las funciones de los programas de la unidad. Todos los datos son simulados.
"""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import erfc

from calor_1d import crank_nicolson, explicito, implicito, resolver
from flujo_calor import flujo
from laplace_directo import sistema_laplace
from liebmann import liebmann, placa
from placa_aislada import sistema_aislado_abajo


def titulo(texto):
    print("\n" + texto)


def interior(T_sup, T_inf, T_izq, T_der, n):
    """Resuelve Laplace (Dirichlet) y devuelve la malla completa (n+2) x (n+2)."""
    A, b = sistema_laplace(T_sup, T_inf, T_izq, T_der, n)
    T = placa(n, T_sup, T_inf, T_izq, T_der)
    T[1:-1, 1:-1] = spsolve(csr_matrix(A), b).reshape(n, n)
    return T


# E1. Clasificación: A u_xx + B u_xy + C u_yy + D = 0  ->  B^2 - 4AC
titulo("E1")
for nombre, (A, B, C) in {"(a) u_xx + 2u_xy + u_yy": (1, 2, 1),
                          "(b) 3u_xx - u_yy": (3, 0, -1),
                          "(c) u_xx + 4u_xy + 5u_yy": (1, 4, 5)}.items():
    d = B**2 - 4 * A * C
    tipo = "elíptica" if d < 0 else ("parabólica" if d == 0 else "hiperbólica")
    print(f"   {nombre}: B^2 - 4AC = {d}  ->  {tipo}")

# E2. Placa 40 cm x 40 cm: sup 200, inf 20, izq 100, der 60
titulo("E2")
for n in [3, 7]:
    T = interior(200, 20, 100, 60, n)
    d = 40 / (n + 1)                             # tamaño de la malla, cm
    c, p, q = int(20 / d), int(30 / d), int(10 / d)   # índices de x o y = 20, 30, 10 cm
    print(f"   n = {n}: T(20,20) = {T[c, c]:.4f}  T(20,30) = {T[p, c]:.4f}  T(10,30) = {T[p, q]:.4f}")
    if n == 3:
        for j in range(3, 0, -1):
            print("      " + "  ".join(f"T{i}{j} = {T[j, i]:8.4f}" for i in range(1, 4)))

# E3. Potencial en una canaleta cuadrada de 2 cm (Electrónica): tapa a 10 V, resto a 0 V
titulo("E3")
a, V0 = 2.0, 10.0
nn = np.arange(1, 400, 2)
# sinh(n pi y/a)/sinh(n pi) escrito con exponenciales para no desbordar
V_ex = lambda x, y: np.sum(4 * V0 / (nn * np.pi) * np.sin(nn * np.pi * x / a)
                           * np.exp(nn * np.pi * (y / a - 1)) * (1 - np.exp(-2 * nn * np.pi * y / a))
                           / (1 - np.exp(-2 * nn * np.pi)))
for d in [0.5, 0.25, 0.125]:
    n = int(round(a / d)) - 1
    V = interior(V0, 0, 0, 0, n)
    i, j = int(round(1 / d)), int(round(1.5 / d))
    print(f"   dx = {d}: V(1, 1.5) = {V[j, i]:.4f} V  V(1, 1) = {V[i, i]:.4f} V")
print(f"   exacta: V(1, 1.5) = {V_ex(1, 1.5):.4f} V  V(1, 1) = {V_ex(1, 1):.4f} V")

# E4. Liebmann en la placa del E2 con n = 7
titulo("E4")
n = 7
lam_opt = 2 / (1 + np.sin(np.pi / (n + 1)))
for lam in [1.0, 1.2, 1.5, lam_opt, 1.8]:
    T = placa(n, 200, 20, 100, 60)
    it, ea = liebmann(T, lam=lam, es=0.01)
    print(f"   lambda = {lam:.4f}: {it:3d} iteraciones  T(20,20) = {T[4, 4]:.4f}")

# E5. Flujo de calor en la placa del E2 (n = 3), k' = 0.49 cal/(s cm °C), dx = 10 cm
titulo("E5")
T = interior(200, 20, 100, 60, 3)
qx, qy, qn, th = flujo(T, k=0.49, dx=10, dy=10)
for (i, j) in [(2, 2), (1, 3), (3, 1)]:
    print(f"   ({i},{j}): qx = {qx[j-1, i-1]:.4f}  qy = {qy[j-1, i-1]:.4f}  "
          f"qn = {qn[j-1, i-1]:.4f}  theta = {th[j-1, i-1]:.2f}°")

# E6. Placa de montaje de un motor (Mecatrónica): borde inferior aislado
titulo("E6")
for n in [3, 7]:
    A, b = sistema_aislado_abajo(T_sup=90, T_izq=30, T_der=30, n=n)
    T = np.linalg.solve(A, b).reshape(n + 1, n)
    c = (n - 1) // 2
    print(f"   n = {n}: borde aislado, centro T(10,0) = {T[0, c]:.4f}  centro T(10,10) = {T[(n + 1) // 2, c]:.4f}")
    if n == 3:
        for j in range(3, -1, -1):
            print("      " + "  ".join(f"T{i}{j} = {T[j, i - 1]:7.4f}" for i in range(1, 4)))

# E7. Costo: Liebmann frente a solución directa dispersa (Sistemas)
titulo("E7")
for n in [9, 19, 39]:
    lo = 2 / (1 + np.sin(np.pi / (n + 1)))
    res = []
    for lam in [1.0, lo]:
        T = placa(n, 200, 20, 100, 60)
        it, _ = liebmann(T, lam=lam, es=1e-4, max_iter=20000)
        res.append(it)
    Td = interior(200, 20, 100, 60, n)
    print(f"   n = {n}: {n * n} incógnitas, Gauss-Seidel {res[0]} it., lambda_opt = {lo:.4f}: {res[1]} it.,"
          f"  diferencia máx. con la directa {np.abs(T - Td).max():.1e}")

# E8. Resistencia impresa en una placa cerámica (Electrónica): Poisson
titulo("E8")
L8, s, Tb = 4.0, 20.0, 30.0                     # cm, q/k en °C/cm^2, borde
centros = []
for h in [1.0, 0.5, 0.25, 0.125]:
    n = int(round(L8 / h)) - 1
    A, b = sistema_laplace(Tb, Tb, Tb, Tb, n)
    b += h**2 * s
    T = spsolve(csr_matrix(A), b).reshape(n, n)
    centros.append(T[n // 2, n // 2])
    print(f"   h = {h}: {n * n:4d} incógnitas, T centro = {centros[-1]:.4f} °C")
dif = np.diff(centros)
print(f"   diferencias sucesivas {np.round(dif, 4)}, cocientes {np.round(dif[:-1] / dif[1:], 2)}")
nn = np.arange(1, 200, 2)
u = sum(16 / np.pi**4 / (m * k * (m**2 + k**2)) * np.sin(m * np.pi / 2) * np.sin(k * np.pi / 2)
        for m in nn for k in nn)                # cuadrado unidad, u_xx + u_yy = -1, centro
print(f"   exacta (serie doble): T centro = {Tb + s * L8**2 * u:.4f} °C")

# E9. Explícito a mano: barra de 4 cm, k = 0.5 cm^2/s, dx = 1 cm, T0 = 0, extremos 100 y 50
titulo("E9")
for dt, pasos in [(0.5, 2), (1.5, 4)]:
    lam = 0.5 * dt / 1.0**2
    T = np.zeros(3)
    print(f"   dt = {dt} s, lambda = {lam}")
    for l in range(1, pasos + 1):
        T = explicito(T, lam, 100, 50)
        print(f"      paso {l}: " + "  ".join(f"{v:9.4f}" for v in T))

# E10. Eje de acero que sale del horno (Mecatrónica): 200 °C, extremos a 20 °C
titulo("E10")
L10, k10, dx = 20.0, 0.12, 2.0
t_fin = 300.0
xs = np.arange(dx, L10, dx)
nn = np.arange(1, 400, 2)
exacta = 20 + 180 * np.sum(4 / (nn * np.pi) * np.sin(nn * np.pi / 2)
                           * np.exp(-nn**2 * np.pi**2 * k10 * t_fin / L10**2))
print(f"   exacta T(10 cm, 300 s) = {exacta:.4f} °C")
for dt in [10.0, 50.0]:
    lam = k10 * dt / dx**2
    pasos = int(round(t_fin / dt))
    fila = []
    for met in (explicito, implicito, crank_nicolson):
        T = resolver(met, np.full(len(xs), 200.0), lam, 20, 20, pasos)
        fila.append(T[len(xs) // 2])
    print(f"   dt = {dt} s (lambda = {lam:.2f}): explícito {fila[0]:.4f}  implícito {fila[1]:.4f}  C-N {fila[2]:.4f}")

# E11. Difusión de dopante en silicio (Electrónica): C(0) = Cs, C(10 um) = 0
titulo("E11")
D, Lm, dx, dt, tf = 0.5, 10.0, 0.25, 0.1, 4.0    # um^2/h, um, um, h, h
x = np.arange(dx, Lm, dx)
C = resolver(crank_nicolson, np.zeros(len(x)), D * dt / dx**2, 1.0, 0.0, int(round(tf / dt)))
ex = erfc(x / (2 * np.sqrt(D * tf)))
for xv in [1.0, 2.0, 4.0]:
    i = int(round(xv / dx)) - 1
    print(f"   x = {xv} um: C/Cs = {C[i]:.5f}  erfc = {ex[i]:.5f}")
i = np.where(C < 0.01)[0][0]                    # primer nodo por debajo de 0.01
xj = x[i - 1] + (0.01 - C[i - 1]) * (x[i] - x[i - 1]) / (C[i] - C[i - 1])   # interpolación lineal
print(f"   lambda = {D * dt / dx**2}; profundidad para C/Cs = 0.01: {xj:.3f} um  "
      f"(exacta {2 * np.sqrt(D * tf) * 1.821386:.3f} um)")

# E12. Costo por exactitud en la barra del ejemplo 30.1 (Sistemas): dx = 0.5 cm, t = 12 s
titulo("E12")
from calor_1d import analitica
k, L = 0.835, 10.0
dx = 0.5
x = np.arange(dx, L, dx)
ex = analitica(6.0, 12.0, k, L, 100, 50)
i6 = int(round(6.0 / dx)) - 1
print(f"   analítica T(6, 12) = {ex:.4f};  dt máximo estable del explícito = {0.5 * dx**2 / k:.4f} s")
for nombre, met, dt in [("explícito", explicito, 0.1), ("implícito", implicito, 0.5),
                        ("C-N", crank_nicolson, 0.5), ("C-N", crank_nicolson, 2.0)]:
    pasos = int(round(12.0 / dt))
    T = resolver(met, np.zeros(len(x)), k * dt / dx**2, 100, 50, pasos)
    print(f"   {nombre:9s} dt = {dt}: {pasos:3d} pasos  T(6) = {T[i6]:.4f}  error = {ex - T[i6]:.4f}")

# E13. Raíz de x^3 - x - 1: iteraciones hasta |ea| < 1e-6 %
titulo("E13")
f = lambda x: x**3 - x - 1
df = lambda x: 3 * x**2 - 1
es = 1e-6


def contar(paso, x0):
    x, it = x0, 0
    while True:
        it += 1
        xn = paso(x)
        if abs((xn[0] - x[0]) / xn[0]) * 100 < es:
            return it, xn[0]
        x = xn


def biseccion(intervalo):
    _, a, b = intervalo
    m = (a + b) / 2
    return (m, a, m) if f(a) * f(m) < 0 else (m, m, b)


def falsa(intervalo):
    _, a, b = intervalo
    m = b - f(b) * (a - b) / (f(a) - f(b))
    return (m, a, m) if f(a) * f(m) < 0 else (m, m, b)


for nombre, paso, x0 in [("bisección [1, 2]", biseccion, (2.0, 1.0, 2.0)),
                         ("falsa posición [1, 2]", falsa, (2.0, 1.0, 2.0)),
                         ("Newton x0 = 1.5", lambda v: (v[0] - f(v[0]) / df(v[0]),), (1.5,)),
                         ("secante 1, 2", lambda v: (v[0] - f(v[0]) * (v[1] - v[0]) / (f(v[1]) - f(v[0])), v[0]),
                          (2.0, 1.0))]:
    it, r = contar(paso, x0)
    print(f"   {nombre:22s}: {it:2d} iteraciones, raíz = {r:.10f}")

# E14. Mismo trabajo, distintos métodos: integración y EDO
titulo("E14")
for n in [2, 4, 8, 16]:
    x = np.linspace(0, np.pi, n + 1)
    y = np.sin(x)
    tr = np.pi / n * (y[0] + 2 * y[1:-1].sum() + y[-1]) / 2
    si = np.pi / n / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1])
    print(f"   n = {n:2d} ({n + 1:2d} evaluaciones): trapecio {tr:.6f} (E = {2 - tr:.2e})  "
          f"Simpson {si:.6f} (E = {2 - si:.2e})")
g = lambda x, y: y
for nombre, h, orden in [("Euler", 1 / 16, 1), ("Heun", 1 / 8, 2), ("RK4", 1 / 4, 4)]:
    y = 1.0
    for i in range(int(round(1 / h))):
        if orden == 1:
            y = y + h * g(0, y)
        elif orden == 2:
            k1 = g(0, y); k2 = g(0, y + h * k1)
            y = y + h * (k1 + k2) / 2
        else:
            k1 = g(0, y); k2 = g(0, y + h * k1 / 2); k3 = g(0, y + h * k2 / 2); k4 = g(0, y + h * k3)
            y = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    print(f"   {nombre:5s} h = {h}: 16 evaluaciones, y(1) = {y:.6f}  E = {np.e - y:.2e}")
