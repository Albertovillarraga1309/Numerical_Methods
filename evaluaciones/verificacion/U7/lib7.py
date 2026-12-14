"""Utilidades para los bancos de la Unidad 7 (ecuaciones diferenciales parciales).
Todas las cifras de las soluciones se calculan aquí con NumPy: las mallas elípticas se resuelven
de forma directa (numpy.linalg.solve) y con el método de Liebmann; las parabólicas, con los
métodos explícito, implícito simple y de Crank-Nicolson escritos como sistemas de EDO
(método de líneas)."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "U4"))
from lib4 import num, sig, nf, letras, escribir as _escribir, ejecutar, RAIZ, CH, BU  # mismos formatos que U3 a U6
from lib import bmat, vec


def escribir(EJ, banco, prefijo, titulo, niveles, nombre_script, excluidos=()):
    _escribir(EJ, banco, prefijo, titulo, niveles, nombre_script, excluidos)
    ruta = f"{RAIZ}/bancos/{banco}/ejercicios.tex"
    with open(ruta) as f:
        t = f.read()
    with open(ruta, "w") as f:
        f.write(t.replace("verificacion/U4/", "verificacion/U7/", 1))


# ================================================================== ELÍPTICAS
class Malla:
    """Malla rectangular T[i, j] (i en x, j en y) con nodos incógnita y una regla de Gauss-Seidel
    por nodo. La regla(T, i, j) devuelve el valor despejado del nodo (lineal en T)."""

    def __init__(self, nx, ny, incognitas, regla, T0=None):
        self.T = np.zeros((nx + 1, ny + 1)) if T0 is None else np.array(T0, float)
        self.nodos = list(incognitas)  # en el orden del recorrido
        self.regla = regla

    def sistema(self):
        """Matriz A y vector b de T_k - regla_k(T) = 0 (se obtienen por linealidad)."""
        n = len(self.nodos); T = self.T.copy()
        for (i, j) in self.nodos:
            T[i, j] = 0.0
        c0 = np.array([self.regla(T, i, j) for (i, j) in self.nodos])
        A = np.eye(n)
        for m, (p, q) in enumerate(self.nodos):
            T[p, q] = 1.0
            A[:, m] -= np.array([self.regla(T, i, j) for (i, j) in self.nodos]) - c0
            T[p, q] = 0.0
        return A, c0

    def directa(self):
        A, b = self.sistema(); x = np.linalg.solve(A, b); T = self.T.copy()
        for v, (i, j) in zip(x, self.nodos):
            T[i, j] = v
        return T

    def liebmann(self, lam=1.0, es=None, tol=None, imax=500, guardar=3):
        """Gauss-Seidel con sobrerrelajación. Para si max ea <= es (%) o max|cambio| <= tol.
        Devuelve T, iteraciones, max ea final, lista con las primeras 'guardar' iteraciones."""
        T = self.T.copy(); hist = []
        for it in range(1, imax + 1):
            eamax = 0.0; dmax = 0.0
            for (i, j) in self.nodos:
                viejo = T[i, j]
                nuevo = lam * self.regla(T, i, j) + (1 - lam) * viejo
                T[i, j] = nuevo
                dmax = max(dmax, abs(nuevo - viejo))
                eamax = max(eamax, abs((nuevo - viejo) / nuevo) * 100 if nuevo != 0 else (100.0 if nuevo != viejo else 0.0))
            if it <= guardar:
                hist.append((T.copy(), eamax))
            if (es is not None and eamax <= es) or (tol is not None and dmax <= tol):
                return T, it, eamax, hist
        raise RuntimeError("Liebmann no convergió")


def placa(nx, ny, abajo, arriba, izq, der):
    """T inicial con bordes de Dirichlet (valores o funciones del índice)."""
    T = np.zeros((nx + 1, ny + 1))
    f = lambda v, k: v(k) if callable(v) else v
    for i in range(nx + 1):
        T[i, 0] = f(abajo, i); T[i, ny] = f(arriba, i)
    for j in range(ny + 1):
        T[0, j] = f(izq, j); T[nx, j] = f(der, j)
    return T


def interiores(nx, ny):
    """Nodos interiores recorridos por filas, de abajo hacia arriba (orden de Chapra)."""
    return [(i, j) for j in range(1, ny) for i in range(1, nx)]


def regla_laplace(T, i, j):
    return (T[i + 1, j] + T[i - 1, j] + T[i, j + 1] + T[i, j - 1]) / 4


def flujos(T, i, j, dx, dy, kp):
    """Flujos de calor con diferencias centradas (Chapra, ecs. 29.14 a 29.18). θ en grados."""
    qx = -kp * (T[i + 1, j] - T[i - 1, j]) / (2 * dx)
    qy = -kp * (T[i, j + 1] - T[i, j - 1]) / (2 * dy)
    qn = np.hypot(qx, qy)
    th = np.degrees(np.arctan2(qy, qx)) % 360
    return qx, qy, qn, th


def tabla_malla(T, nodos_x, nodos_y, d=4, nombre="T", interior_solo=True):
    """Tabla con la fila superior arriba (como la placa)."""
    cols = "c|" + "c" * len(nodos_x)
    out = [r"\[\begin{array}{" + cols + "}"]
    for j in reversed(nodos_y):
        out.append(f"j={j} & " + " & ".join(num(T[i, j], d) for i in nodos_x) + r"\\")
    out.append(r"\hline & " + " & ".join(f"i={i}" for i in nodos_x))
    out.append(r"\end{array}\]")
    return "\n".join(out)


def lista_nodos(T, nodos, d=4, nombre="T", por_linea=3):
    items = [f"{nombre}_{{{i}{j}}}={num(T[i, j], d)}" for (i, j) in nodos]
    filas = [r"\quad ".join(items[k:k + por_linea]) for k in range(0, len(items), por_linea)]
    return r"\[\begin{gathered}" + r"\\ ".join(filas) + r"\end{gathered}\]"


def burden_poisson(a, b, c, d, n, m, f, g, tol=1e-10, N=1000):
    """Algoritmo 12.1 de Burden (Gauss-Seidel; filas de arriba hacia abajo, i de izquierda a derecha;
    para cuando max|cambio| <= tol). Devuelve x, y, w (índices [i, j]) e iteraciones."""
    h = (b - a) / n; k = (d - c) / m
    x = a + h * np.arange(n + 1); y = c + k * np.arange(m + 1)
    lam = h * h / (k * k); mu = 2 * (1 + lam)
    w = np.zeros((n + 1, m + 1))
    for i in range(n + 1):
        w[i, 0] = g(x[i], y[0]); w[i, m] = g(x[i], y[m])
    for j in range(m + 1):
        w[0, j] = g(x[0], y[j]); w[n, j] = g(x[n], y[j])
    for l in range(1, N + 1):
        norm = 0.0
        for j in range(m - 1, 0, -1):
            for i in range(1, n):
                z = (-h * h * f(x[i], y[j]) + w[i + 1, j] + w[i - 1, j] + lam * (w[i, j + 1] + w[i, j - 1])) / mu
                norm = max(norm, abs(z - w[i, j])); w[i, j] = z
        if norm <= tol:
            return x, y, w, l
    raise RuntimeError("sin convergencia")


# ================================================================== PARABÓLICAS
def operador(m, izq, der, dx):
    """Matriz L y función g(t) de la discretización espacial (segunda diferencia centrada) para los
    nodos incógnita. izq/der: ('D', f(t)) Dirichlet, ('N', G) derivada dT/dx = G conocida,
    ('R', beta, Ta) convección -k' dT/dx = h (Ta - T) en x=0 con beta = h/k' (solo izquierda).
    m = número de nodos interiores. Con Neumann/Robin el nodo del extremo es incógnita."""
    nodos = list(range(1, m + 1))
    if izq[0] != "D":
        nodos = [0] + nodos
    if der[0] != "D":
        nodos = nodos + [m + 1]
    n = len(nodos); L = np.zeros((n, n))
    for r, i in enumerate(nodos):
        L[r, r] = -2
        if r > 0: L[r, r - 1] = 1
        if r < n - 1: L[r, r + 1] = 1
    if izq[0] == "N":
        L[0, 1] = 2
    elif izq[0] == "R":
        L[0, 1] = 2; L[0, 0] = -2 - 2 * dx * izq[1]
    if der[0] != "D":
        L[-1, -2] = 2

    def g(t):
        v = np.zeros(n)
        if izq[0] == "D": v[0] += izq[1](t)
        elif izq[0] == "N": v[0] += -2 * dx * izq[1]
        else: v[0] += 2 * dx * izq[1] * izq[2]
        if der[0] == "D": v[-1] += der[1](t)
        else: v[-1] += 2 * dx * der[1]
        return v
    return nodos, L, g


def parabolica(metodo, T0, lam, dt, pasos, L, g, fuente=None, guardar=None):
    """Avanza 'pasos' pasos. metodo: 'explicito', 'implicito' o 'cn'. T0: valores de los nodos
    incógnita. fuente(t) (opcional): término dt*S que se suma (ya multiplicado por dt).
    Devuelve la lista de vectores en cada paso (incluido el inicial)."""
    n = len(T0); I = np.eye(n); T = np.array(T0, float); res = [T.copy()]
    for l in range(pasos):
        t0, t1 = l * dt, (l + 1) * dt
        s0 = fuente(t0) if fuente else 0; s1 = fuente(t1) if fuente else 0
        if metodo == "explicito":
            T = T + lam * (L @ T + g(t0)) + s0
        elif metodo == "implicito":
            T = np.linalg.solve(I - lam * L, T + lam * g(t1) + s1)
        elif metodo == "cn":
            T = np.linalg.solve(2 * I - lam * L, (2 * I + lam * L) @ T + lam * (g(t0) + g(t1)) + s0 + s1)
        else:
            raise ValueError(metodo)
        res.append(T.copy())
    return res


def thomas(e, f, g_, r):
    """Algoritmo de Thomas (Chapra, fig. 11.2): e subdiagonal (e[0] sin uso), f diagonal,
    g superdiagonal (g[-1] sin uso), r lado derecho."""
    n = len(f); f = np.array(f, float); r = np.array(r, float); e = np.array(e, float)
    for k in range(1, n):
        e[k] = e[k] / f[k - 1]; f[k] -= e[k] * g_[k - 1]
    for k in range(1, n):
        r[k] -= e[k] * r[k - 1]
    x = np.zeros(n); x[-1] = r[-1] / f[-1]
    for k in range(n - 2, -1, -1):
        x[k] = (r[k] - g_[k] * x[k + 1]) / f[k]
    return x


def tridiag_tex(A, b, d=6, incog=None):
    """Sistema tridiagonal en LaTeX."""
    n = len(b)
    inc = incog or [f"T_{k+1}" for k in range(n)]
    return (r"\[" + bmat(A, d) + r"\begin{bmatrix}" + r"\\ ".join(inc) + r"\end{bmatrix}=" + vec(b, d) + r"\]")


def tabla(cols, d=4):
    """cols = [(encabezado, valores)] -> arreglo LaTeX."""
    n = len(cols[0][1])
    out = [r"\[\begin{array}{" + "r" * len(cols) + "}", " & ".join(h for h, _ in cols) + r"\\ \hline"]
    for i in range(n):
        out.append(" & ".join(v if isinstance(v, str) else num(v, d) for v in (c[1][i] for c in cols)) + r"\\")
    out.append(r"\end{array}\]")
    return "\n".join(out)
