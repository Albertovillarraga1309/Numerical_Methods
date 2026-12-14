"""Utilidades para los bancos de la Unidad 5 (integración y derivación numérica).
Todas las cifras de las soluciones se calculan aquí con NumPy y se comparan con SciPy."""
import os, sys
import numpy as np
from scipy import integrate

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "U4"))
from lib4 import num, sig, nf, letras, escribir as _escribir, ejecutar, RAIZ, CH, BU  # mismos formatos que U3 y U4


def escribir(EJ, banco, prefijo, titulo, niveles, nombre_script, excluidos=()):
    _escribir(EJ, banco, prefijo, titulo, niveles, nombre_script, excluidos)
    # la cabecera de lib4 dice U4: se corrige la ruta del script
    ruta = f"{RAIZ}/bancos/{banco}/ejercicios.tex"
    with open(ruta) as f:
        t = f.read()
    with open(ruta, "w") as f:
        f.write(t.replace("verificacion/U4/", "verificacion/U5/", 1))


def et(v, vt):
    """Error relativo porcentual verdadero (valor absoluto)."""
    return abs((vt - v) / vt) * 100


# ------------------------------------------------------------------ integración
def trap(y, h):
    """Trapecio de aplicación múltiple con paso constante h."""
    y = np.asarray(y, float)
    return h / 2 * (y[0] + 2 * y[1:-1].sum() + y[-1])


def simp13(y, h):
    """Simpson 1/3 de aplicación múltiple (número par de segmentos)."""
    y = np.asarray(y, float); n = len(y) - 1
    assert n % 2 == 0 and n > 0
    return h / 3 * (y[0] + 4 * y[1:-1:2].sum() + 2 * y[2:-1:2].sum() + y[-1])


def simp38(y, h):
    """Simpson 3/8 simple (3 segmentos)."""
    y = np.asarray(y, float); assert len(y) == 4
    return 3 * h / 8 * (y[0] + 3 * y[1] + 3 * y[2] + y[3])


def simp_mult(y, h):
    """Simpson de aplicación múltiple: 1/3 en los primeros segmentos y 3/8 en los
    tres últimos si n es impar (Chapra, fig. 21.13c). Devuelve (I, I13, I38)."""
    y = np.asarray(y, float); n = len(y) - 1
    if n == 1:
        return trap(y, h), None, None
    if n % 2 == 0:
        I = simp13(y, h); return I, I, 0.0
    if n == 3:
        I = simp38(y, h); return I, 0.0, I
    a = simp13(y[:n - 2], h); b = simp38(y[n - 3:], h)
    return a + b, a, b


def desigual(x, y, detalle=False):
    """Datos desiguales (Chapra, fig. 21.15b): Simpson 3/8 o 1/3 en los grupos de
    segmentos de igual ancho y trapecio en los segmentos aislados.
    Devuelve I y, si detalle, la lista de (regla, x_ini, x_fin, valor)."""
    x = np.asarray(x, float); y = np.asarray(y, float); n = len(x) - 1
    h = np.diff(x); partes = []; i = 0; tol = 1e-9
    while i < n:
        k = 1
        while i + k < n and abs(h[i + k] - h[i]) < tol * max(1, abs(h[i])):
            k += 1
        # k segmentos iguales a partir de i: se usan grupos de 3 (3/8) y 2 (1/3)
        # k segmentos iguales: 1 -> trapecio; impar >= 3 -> un 3/8 y el resto con 1/3; par -> 1/3
        j = i
        if k == 1:
            partes.append(("Trapecio", x[j], x[j + 1], h[j] * (y[j] + y[j + 1]) / 2)); j += 1; k = 0
        elif k % 2 == 1:
            partes.append(("Simpson 3/8", x[j], x[j + 3], simp38(y[j:j + 4], h[j]))); j += 3; k -= 3
        while k > 0:
            partes.append(("Simpson 1/3", x[j], x[j + 2], simp13(y[j:j + 3], h[j]))); j += 2; k -= 2
        i = j
    I = sum(p[3] for p in partes)
    return (I, partes) if detalle else I


def trap_desigual(x, y):
    x = np.asarray(x, float); y = np.asarray(y, float)
    return float(np.sum(np.diff(x) * (y[1:] + y[:-1]) / 2))


def tabla_partes(partes, d=6):
    filas = [rf"\text{{{r}}} & [{num(a,6)},\ {num(b,6)}] & {num(v,d)}" for r, a, b, v in partes]
    return (r"\[\begin{array}{llr}\text{Regla} & \text{Tramo} & I\\ \hline "
            + r"\\ ".join(filas)
            + r"\\ \hline & \text{Total} & " + num(sum(p[3] for p in partes), d) + r"\end{array}\]")


def datos(x, y, nx="x", ny="f(x)", d=6):
    """Tabla horizontal de datos."""
    c = "c" * len(x)
    return (r"\[\begin{array}{c|" + c + "}" + nx + " & " + " & ".join(num(v, d) for v in x)
            + r"\\ \hline " + ny + " & " + " & ".join(num(v, d) for v in y) + r"\end{array}\]")


def datos2(x, y, nx="x", ny="f(x)", d=6, corte=None):
    """Tabla horizontal partida en dos si tiene muchas columnas."""
    n = len(x); corte = corte or (n + 1) // 2
    if n <= 9:
        return datos(x, y, nx, ny, d)
    return datos(x[:corte], y[:corte], nx, ny, d) + "\n" + datos(x[corte:], y[corte:], nx, ny, d)


def valores(f, a, b, n):
    x = np.linspace(a, b, n + 1); return x, np.array([f(t) for t in x], float)


# ------------------------------------------------------------------ derivación
# Fórmulas de Chapra (fig. 23.1 a 23.3); h constante.
def adelante1(f, x, h):   return (f(x + h) - f(x)) / h
def atras1(f, x, h):      return (f(x) - f(x - h)) / h
def centrada2(f, x, h):   return (f(x + h) - f(x - h)) / (2 * h)
def adelante2(f, x, h):   return (-f(x + 2 * h) + 4 * f(x + h) - 3 * f(x)) / (2 * h)
def atras2(f, x, h):      return (3 * f(x) - 4 * f(x - h) + f(x - 2 * h)) / (2 * h)
def centrada4(f, x, h):   return (-f(x + 2 * h) + 8 * f(x + h) - 8 * f(x - h) + f(x - 2 * h)) / (12 * h)
def seg_centrada2(f, x, h):  return (f(x + h) - 2 * f(x) + f(x - h)) / h ** 2
def seg_centrada4(f, x, h):  return (-f(x + 2 * h) + 16 * f(x + h) - 30 * f(x) + 16 * f(x - h) - f(x - 2 * h)) / (12 * h ** 2)
def seg_adelante2(f, x, h):  return (-f(x + 3 * h) + 4 * f(x + 2 * h) - 5 * f(x + h) + 2 * f(x)) / h ** 2
def seg_atras2(f, x, h):     return (2 * f(x) - 5 * f(x - h) + 4 * f(x - 2 * h) - f(x - 3 * h)) / h ** 2


def lagrange_deriv(x0, x1, x2, f0, f1, f2, x):
    """Ecuación 23.9 de Chapra: derivada de la parábola por tres puntos (espaciamiento cualquiera)."""
    return (f0 * (2 * x - x1 - x2) / ((x0 - x1) * (x0 - x2))
            + f1 * (2 * x - x0 - x2) / ((x1 - x0) * (x1 - x2))
            + f2 * (2 * x - x0 - x1) / ((x2 - x0) * (x2 - x1)))


def deriv_tabla(x, y):
    """Derivada en cada punto de una tabla equiespaciada, O(h^2):
    adelante en el primero, centrada en los interiores y atrás en el último."""
    x = np.asarray(x, float); y = np.asarray(y, float); h = x[1] - x[0]
    d = np.empty_like(y)
    d[0] = (-y[2] + 4 * y[1] - 3 * y[0]) / (2 * h)
    d[1:-1] = (y[2:] - y[:-2]) / (2 * h)
    d[-1] = (3 * y[-1] - 4 * y[-2] + y[-3]) / (2 * h)
    assert np.allclose(d, np.gradient(y, h, edge_order=2))
    return d


def deriv2_tabla(x, y):
    """Segunda derivada O(h^2) en cada punto de una tabla equiespaciada (4 puntos en los extremos)."""
    x = np.asarray(x, float); y = np.asarray(y, float); h = x[1] - x[0]
    d = np.empty_like(y)
    d[0] = (2 * y[0] - 5 * y[1] + 4 * y[2] - y[3]) / h ** 2
    d[1:-1] = (y[2:] - 2 * y[1:-1] + y[:-2]) / h ** 2
    d[-1] = (2 * y[-1] - 5 * y[-2] + 4 * y[-3] - y[-4]) / h ** 2
    return d


def deriv_desigual(x, y):
    """Derivada en cada punto con la ecuación 23.9 (tres puntos consecutivos; en los extremos,
    los tres primeros o los tres últimos)."""
    x = np.asarray(x, float); y = np.asarray(y, float); n = len(x); d = np.empty(n)
    for i in range(n):
        k = min(max(i - 1, 0), n - 3)
        d[i] = lagrange_deriv(x[k], x[k + 1], x[k + 2], y[k], y[k + 1], y[k + 2], x[i])
    return d


def fila(*cols):
    return " & ".join(cols) + r"\\"
