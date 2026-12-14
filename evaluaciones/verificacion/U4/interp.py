"""Interpolación: diferencias divididas, Lagrange y trazadores (con texto LaTeX)."""
import numpy as np
from lib4 import num, nf, bmat, vec


def difdiv(x, y):
    """Tabla de diferencias divididas F[i][j] = f[x_i, ..., x_{i+j}]."""
    n = len(x); F = np.full((n, n), np.nan); F[:, 0] = y
    for j in range(1, n):
        for i in range(n - j):
            F[i, j] = (F[i + 1, j - 1] - F[i, j - 1]) / (x[i + j] - x[i])
    return F


def tabla_dd(x, y, d=6, max_orden=None):
    x = np.array(x, float); F = difdiv(x, np.array(y, float)); n = len(x)
    m = n if max_orden is None else max_orden + 1
    enc = ["i", "x_i", "f(x_i)"] + [["", "", r"f[\,,\,]", r"f[\,,\,,\,]", r"f[\,,\,,\,,\,]", r"\text{orden 4}", r"\text{orden 5}"][j] for j in range(2, m + 1)]
    enc = ["i", "x_i", "f(x_i)"] + [f"\\text{{orden }}{j}" for j in range(1, m)]
    filas = []
    for i in range(n):
        filas.append(" & ".join([str(i), num(x[i], 6)] + [num(F[i, j], d) if not np.isnan(F[i, j]) else "" for j in range(m)]))
    return (r"\[\begin{array}{" + "r" * (m + 2) + "}" + " & ".join(enc) + r"\\ \hline " + r"\\ ".join(filas)
            + r"\end{array}\]"), F


def newton_terminos(x, F, xe, grados):
    """Valores f_n(xe) para n en grados, con R_n ≈ siguiente término (ecuación 18.18 de Chapra)."""
    x = np.array(x, float); out = []; f = F[0, 0]; prod = 1.0; vals = [f]
    for k in range(1, len(x)):
        prod *= (xe - x[k - 1]); f += F[0, k] * prod; vals.append(f)
    for n in grados:
        R = vals[n + 1] - vals[n] if n + 1 < len(vals) else np.nan
        out.append((n, vals[n], R))
    return out


def lagrange_val(x, y, xe):
    x = np.array(x, float); L = []
    for i in range(len(x)):
        L.append(np.prod([(xe - x[j]) / (x[i] - x[j]) for j in range(len(x)) if j != i]))
    L = np.array(L); return L, L @ np.array(y, float)


def lagrange_texto(x, y, xe, d=6, nombre="f"):
    L, v = lagrange_val(x, y, xe); n = len(x) - 1
    t = []
    for i in range(len(x)):
        num_ = "".join(f"({num(xe,6)}-{nf(x[j],6)})" for j in range(len(x)) if j != i)
        den_ = "".join(f"({num(x[i],6)}-{nf(x[j],6)})" for j in range(len(x)) if j != i)
        t.append(f"L_{i}({num(xe,6)})&=\\frac{{{num_}}}{{{den_}}}={num(L[i],d)}")
    s = (r"\[\begin{aligned}" + r"\\ ".join(t) + r"\end{aligned}\]" + "\n"
         + f"\\[{nombre}_{n}({num(xe,6)})=" + "+".join(f"{nf(y[i],6)}({nf(L[i],d)})" for i in range(len(x)))
         + f"={num(v,d)}\\]")
    return s, v


# ---------------------------------------------------------------- trazadores cúbicos (forma de Chapra, con f'')
def spline_f2(x, y, tipo="natural", dp0=None, dpn=None):
    """Segundas derivadas en los nodos. tipo natural (f''=0 en extremos) o sujeto (f' dada)."""
    x = np.array(x, float); y = np.array(y, float); n = len(x) - 1; h = np.diff(x)
    A = np.zeros((n + 1, n + 1)); b = np.zeros(n + 1)
    for i in range(1, n):
        A[i, i - 1] = h[i - 1]; A[i, i] = 2 * (h[i - 1] + h[i]); A[i, i + 1] = h[i]
        b[i] = 6 / h[i] * (y[i + 1] - y[i]) + 6 / h[i - 1] * (y[i - 1] - y[i])
    if tipo == "natural":
        A[0, 0] = 1; A[n, n] = 1
    else:
        A[0, 0] = 2 * h[0]; A[0, 1] = h[0]; b[0] = 6 * ((y[1] - y[0]) / h[0] - dp0)
        A[n, n - 1] = h[n - 1]; A[n, n] = 2 * h[n - 1]; b[n] = 6 * (dpn - (y[n] - y[n - 1]) / h[n - 1])
    f2 = np.linalg.solve(A, b)
    return f2, A, b


def spline_tramo(x, xe):
    return int(min(max(np.searchsorted(x, xe), 1), len(x) - 1))


def spline_eval(x, y, f2, xe, der=0):
    """Valor (der=0), primera (1) o segunda (2) derivada del trazador; i = índice del extremo derecho."""
    x = np.array(x, float); y = np.array(y, float); i = spline_tramo(x, xe); h = x[i] - x[i - 1]
    A, B = x[i] - xe, xe - x[i - 1]
    if der == 0:
        return (f2[i - 1] / (6 * h) * A ** 3 + f2[i] / (6 * h) * B ** 3
                + (y[i - 1] / h - f2[i - 1] * h / 6) * A + (y[i] / h - f2[i] * h / 6) * B)
    if der == 1:
        return (-f2[i - 1] / (2 * h) * A ** 2 + f2[i] / (2 * h) * B ** 2
                - (y[i - 1] / h - f2[i - 1] * h / 6) + (y[i] / h - f2[i] * h / 6))
    return f2[i - 1] / h * A + f2[i] / h * B


def spline_coefs(x, y, f2):
    """Coeficientes de S_j(x)=a_j+b_j(x-x_j)+c_j(x-x_j)^2+d_j(x-x_j)^3 (forma de Burden)."""
    x = np.array(x, float); y = np.array(y, float); h = np.diff(x); n = len(h)
    a = y[:-1]; c = f2[:-1] / 2; d = (f2[1:] - f2[:-1]) / (6 * h)
    b = (y[1:] - y[:-1]) / h - h * (2 * f2[:-1] + f2[1:]) / 6
    return a, b, c, d


def spline_texto(x, y, tipo="natural", dp0=None, dpn=None, d=5, var="x"):
    """Planteamiento y solución del sistema tridiagonal en f''_i."""
    x = np.array(x, float); y = np.array(y, float); n = len(x) - 1
    f2, A, b = spline_f2(x, y, tipo, dp0, dpn)
    if tipo == "natural":
        inc = list(range(1, n)); As = A[1:n, 1:n]; bs = b[1:n]
        cond = r"Trazador natural: $f''(" + num(x[0], 6) + ")=f''(" + num(x[n], 6) + r")=0$."
    else:
        inc = list(range(0, n + 1)); As = A; bs = b
        cond = (r"Trazador sujeto: $f'(" + num(x[0], 6) + f")={num(dp0,6)}$ y $f'(" + num(x[n], 6) + f")={num(dpn,6)}$. "
                r"En los extremos se agregan $2h_0f''_0+h_0f''_1=6\left[\dfrac{f_1-f_0}{h_0}-f'_0\right]$ y "
                r"$h_{n-1}f''_{n-1}+2h_{n-1}f''_n=6\left[f'_n-\dfrac{f_n-f_{n-1}}{h_{n-1}}\right]$.")
    t = cond + r"""
En cada nodo interior (ecuación 18.37 de Chapra):
\[
\begin{aligned}&(x_i-x_{i-1})f''_{i-1}+2(x_{i+1}-x_{i-1})f''_i+(x_{i+1}-x_i)f''_{i+1}\\&\qquad=\frac{6}{x_{i+1}-x_i}[f(x_{i+1})-f(x_i)]+\frac{6}{x_i-x_{i-1}}[f(x_{i-1})-f(x_i)]\end{aligned}
\]
""" + (r"Con $h_i=x_{i+1}-x_i=(" + ", ".join(num(v, 6) for v in np.diff(x)) + r")$ queda el sistema tridiagonal" if True else "") + r"""
\[
""" + bmat(As, 4) + r"\begin{bmatrix}" + r"\\ ".join(f"f''({num(x[i],6)})" for i in inc) + r"\end{bmatrix}=" + vec(bs, d) + r"""
\]
cuya solución, junto con las condiciones de los extremos, es
\[
\begin{aligned}""" + r"\\ ".join(" & ".join(f"f''({num(x[i],6)})&={num(f2[i],d)}" for i in range(k, min(k + 3, n + 1))) for k in range(0, n + 1, 3)) + r"\end{aligned}\]"
    return t, f2


def ec_tramo(x, y, f2, i, d=5, var="x"):
    """Ecuación 18.36 de Chapra para el tramo [x_{i-1}, x_i] ya simplificada en coeficientes."""
    x = np.array(x, float); y = np.array(y, float); h = x[i] - x[i - 1]
    c1, c2 = f2[i - 1] / (6 * h), f2[i] / (6 * h)
    c3, c4 = y[i - 1] / h - f2[i - 1] * h / 6, y[i] / h - f2[i] * h / 6
    def t(c, base):
        return ("+" if c >= 0 else "-") + num(abs(c), d) + base
    s = (t(c1, f"({num(x[i],6)}-{var})^3") + t(c2, f"({var}-{nf(x[i-1],6)})^3")
         + t(c3, f"({num(x[i],6)}-{var})") + t(c4, f"({var}-{nf(x[i-1],6)})"))
    return s.lstrip("+")
