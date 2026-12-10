"""Utilidades para generar soluciones paso a paso (LaTeX) de sistemas lineales."""
import numpy as np
from fractions import Fraction

def num(x, d=4):
    """Formatea un número: enteros sin decimales; si no, d cifras decimales sin ceros sobrantes."""
    if isinstance(x, complex):
        x = x.real
    if abs(x) < 1e-12:
        return "0"
    if abs(x - round(x)) < 1e-9 and abs(x) < 1e7:
        return str(int(round(x)))
    s = f"{x:.{d}f}".rstrip("0").rstrip(".")
    if s in ("-0", "0"):
        s = f"{x:.{d}e}"
    return s

def sig(x, n=6):
    """n cifras significativas."""
    if abs(x) < 1e-14:
        return "0"
    s = f"{x:.{n}g}"
    if "e" in s:
        m, e = s.split("e")
        return f"{m}\\times10^{{{int(e)}}}"
    return s

def bmat(A, d=4):
    A = np.atleast_2d(A)
    rows = [" & ".join(num(v, d) for v in r) for r in A]
    return "\\begin{bmatrix}" + "\\\\ ".join(rows) + "\\end{bmatrix}"

def vec(v, d=4):
    return "\\begin{bmatrix}" + "\\\\ ".join(num(x, d) for x in v) + "\\end{bmatrix}"

def aug(A, b, d=4):
    n = len(b)
    rows = [" & ".join(num(v, d) for v in A[i]) + " & " + num(b[i], d) for i in range(n)]
    return "\\left[\\begin{array}{" + "r" * n + "|r}" + "\\\\ ".join(rows) + "\\end{array}\\right]"

def gauss(A, b, pivot=False, d=4):
    """Eliminación de Gauss; devuelve (x, latex)."""
    A = np.array(A, float); b = np.array(b, float); n = len(b)
    out = [f"\\[{aug(A, b, d)}\\]"]
    for k in range(n - 1):
        if pivot:
            p = k + int(np.argmax(abs(A[k:, k])))
            if p != k:
                A[[k, p]] = A[[p, k]]; b[[k, p]] = b[[p, k]]
                out.append(f"Pivoteo: el mayor $|a_{{i{k+1}}}|$ está en la fila {p+1}; se intercambian $R_{{{k+1}}}\\leftrightarrow R_{{{p+1}}}$.")
        ms = []
        for i in range(k + 1, n):
            m = A[i, k] / A[k, k]
            if abs(m) > 1e-15:
                A[i, k:] -= m * A[k, k:]; b[i] -= m * b[k]
                ms.append(f"m_{{{i+1}{k+1}}}={num(m, d)}")
            A[i, k] = 0.0
        if ms:
            out.append(f"Paso {k+1}: $" + ",\\ ".join(ms) + f"$, \\ $R_i\\leftarrow R_i-m_{{i{k+1}}}R_{{{k+1}}}$:")
            out.append(f"\\[{aug(A, b, d)}\\]")
        elif pivot and p != k:
            out.append(f"\\[{aug(A, b, d)}\\]")
    x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (b[i] - A[i, i + 1:] @ x[i + 1:]) / A[i, i]
    out.append("Sustitución hacia atrás: " + ", ".join(f"$x_{{{i+1}}}={num(x[i], d)}$" for i in range(n - 1, -1, -1)) + ".")
    return x, "\n\n".join(out)

def gauss_jordan(A, b, d=4):
    A = np.array(A, float); b = np.array(b, float); n = len(b)
    out = [f"\\[{aug(A, b, d)}\\]"]
    for k in range(n):
        piv = A[k, k]
        A[k] /= piv; b[k] /= piv
        for i in range(n):
            if i != k:
                m = A[i, k]; A[i] -= m * A[k]; b[i] -= m * b[k]
        out.append(f"Columna {k+1}: se divide $R_{{{k+1}}}$ entre ${num(piv, d)}$ y se anulan los demás elementos de la columna:\n\\[{aug(A, b, d)}\\]")
    out.append("La solución queda en la última columna: " + ", ".join(f"$x_{{{i+1}}}={num(b[i], d)}$" for i in range(n)) + ".")
    return b, "\n\n".join(out)

def lu_doolittle(A):
    A = np.array(A, float); n = len(A)
    L = np.eye(n); U = A.copy()
    for k in range(n - 1):
        for i in range(k + 1, n):
            L[i, k] = U[i, k] / U[k, k]
            U[i, k:] -= L[i, k] * U[k, k:]
            U[i, k] = 0
    return L, U

def crout(A):
    A = np.array(A, float); n = len(A)
    L = np.zeros((n, n)); U = np.eye(n)
    for j in range(n):
        for i in range(j, n):
            L[i, j] = A[i, j] - L[i, :j] @ U[:j, j]
        for k in range(j + 1, n):
            U[j, k] = (A[j, k] - L[j, :j] @ U[:j, k]) / L[j, j]
    return L, U

def fwd(L, b):
    n = len(b); y = np.zeros(n)
    for i in range(n):
        y[i] = (b[i] - L[i, :i] @ y[:i]) / L[i, i]
    return y

def bwd(U, y):
    n = len(y); x = np.zeros(n)
    for i in range(n - 1, -1, -1):
        x[i] = (y[i] - U[i, i + 1:] @ x[i + 1:]) / U[i, i]
    return x

def cholesky(A):
    A = np.array(A, float); n = len(A); L = np.zeros((n, n))
    for k in range(n):
        for i in range(k):
            L[k, i] = (A[k, i] - L[i, :i] @ L[k, :i]) / L[i, i]
        L[k, k] = np.sqrt(A[k, k] - L[k, :k] @ L[k, :k])
    return L

def thomas(e, f, g, r):
    n = len(f); e = list(map(float, e)); f = list(map(float, f)); r = list(map(float, r))
    for k in range(1, n):
        e[k] = e[k] / f[k - 1]; f[k] = f[k] - e[k] * g[k - 1]
    for k in range(1, n):
        r[k] = r[k] - e[k] * r[k - 1]
    x = [0.0] * n; x[-1] = r[-1] / f[-1]
    for k in range(n - 2, -1, -1):
        x[k] = (r[k] - g[k] * x[k + 1]) / f[k]
    return e, f, r, x

def iterar(A, b, metodo="gs", w=1.0, x0=None, es=None, tol=None, imax=200, nmax_tabla=None, d=4):
    """Jacobi ('j'), Gauss-Seidel ('gs') o SOR (gs con w).
    Parada: es (% error relativo aproximado máximo, Chapra) o tol (norma infinito de la diferencia, Burden).
    Devuelve (x, filas) con filas = [(k, x, ea_max(%) o dif_inf)]."""
    A = np.array(A, float); b = np.array(b, float); n = len(b)
    x = np.zeros(n) if x0 is None else np.array(x0, float)
    filas = []
    for k in range(1, imax + 1):
        xv = x.copy()
        if metodo == "j":
            xn = (b - (A @ xv - np.diag(A) * xv)) / np.diag(A)
        else:
            xn = x.copy()
            for i in range(n):
                s = b[i] - A[i, :i] @ xn[:i] - A[i, i + 1:] @ xv[i + 1:]
                xn[i] = (1 - w) * xv[i] + w * s / A[i, i]
        with np.errstate(divide="ignore", invalid="ignore"):
            ea = np.max(np.abs((xn - xv) / xn)) * 100
        dif = np.max(np.abs(xn - xv))
        filas.append((k, xn.copy(), ea, dif))
        x = xn
        if es is not None and ea < es:
            break
        if tol is not None and dif < tol:
            break
        if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 1e12:
            break
    return x, filas

def tabla_iter(filas, n, criterio="ea", d=4, max_filas=None):
    cols = "r" + "r" * n + "r"
    enc = "$k$ & " + " & ".join(f"$x_{{{i+1}}}$" for i in range(n)) + (" & $\\varepsilon_a$ (\\%)" if criterio == "ea" else " & $\\|x^{(k)}-x^{(k-1)}\\|_\\infty$")
    rows = []
    fs = filas if (max_filas is None or len(filas) <= max_filas) else filas[:max_filas - 1] + [None] + filas[-1:]
    for f in fs:
        if f is None:
            rows.append("\\vdots" + " & " * (n + 1)); continue
        k, x, ea, dif = f
        last = sig(ea, 3) if criterio == "ea" else sig(dif, 3)
        if criterio == "ea" and k == 1:
            last = "100"
        rows.append(f"{k} & " + " & ".join(num(v, d) for v in x) + f" & ${last}$")
    return ("\\begin{center}\\small\\begin{tabular}{" + cols + "}\\hline\n" + enc + "\\\\ \\hline\n"
            + "\\\\\n".join(rows) + "\\\\ \\hline\n\\end{tabular}\\end{center}")

def radio_espectral(A, metodo):
    A = np.array(A, float); D = np.diag(np.diag(A)); L = -np.tril(A, -1); U = -np.triu(A, 1)
    T = np.linalg.solve(D, L + U) if metodo == "j" else np.linalg.solve(D - L, U)
    return max(abs(np.linalg.eigvals(T))), T
