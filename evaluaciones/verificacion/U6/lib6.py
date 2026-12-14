"""Utilidades para los bancos de la Unidad 6 (ecuaciones diferenciales ordinarias).
Todas las cifras de las soluciones se calculan aquí con NumPy y se comparan con
soluciones analíticas o con scipy.integrate.solve_ivp (tolerancias muy pequeñas)."""
import os, sys
import numpy as np
from scipy.integrate import solve_ivp

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "U4"))
from lib4 import num, sig, nf, letras, escribir as _escribir, ejecutar, RAIZ, CH, BU  # mismos formatos que U3 a U5


def escribir(EJ, banco, prefijo, titulo, niveles, nombre_script, excluidos=()):
    _escribir(EJ, banco, prefijo, titulo, niveles, nombre_script, excluidos)
    ruta = f"{RAIZ}/bancos/{banco}/ejercicios.tex"
    with open(ruta) as f:
        t = f.read()
    with open(ruta, "w") as f:
        f.write(t.replace("verificacion/U4/", "verificacion/U6/", 1))


# ------------------------------------------------------------------ métodos
def nodos(t0, tf, h):
    n = int(round((tf - t0) / h))
    assert abs(t0 + n * h - tf) < 1e-9 * max(1, abs(tf)), (t0, tf, h)
    return t0 + h * np.arange(n + 1)


def _integrar(paso, f, t0, y0, tf, h):
    t = nodos(t0, tf, h)
    y = np.zeros((len(t), np.size(y0))); y[0] = y0
    for i in range(len(t) - 1):
        y[i + 1] = paso(f, t[i], y[i], h)
    return t, (y[:, 0] if np.ndim(y0) == 0 else y)


def p_euler(f, t, y, h):
    return y + h * np.asarray(f(t, y), float)


def p_heun(f, t, y, h):
    k1 = np.asarray(f(t, y), float); k2 = np.asarray(f(t + h, y + h * k1), float)
    return y + h * (k1 + k2) / 2


def p_pm(f, t, y, h):
    k1 = np.asarray(f(t, y), float)
    return y + h * np.asarray(f(t + h / 2, y + h / 2 * k1), float)


def p_ralston(f, t, y, h):
    k1 = np.asarray(f(t, y), float); k2 = np.asarray(f(t + 3 * h / 4, y + 3 * h / 4 * k1), float)
    return y + h * (k1 / 3 + 2 * k2 / 3)


def p_rk4(f, t, y, h):
    k1 = np.asarray(f(t, y), float)
    k2 = np.asarray(f(t + h / 2, y + h / 2 * k1), float)
    k3 = np.asarray(f(t + h / 2, y + h / 2 * k2), float)
    k4 = np.asarray(f(t + h, y + h * k3), float)
    return y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6


def euler(f, t0, y0, tf, h):   return _integrar(p_euler, f, t0, y0, tf, h)
def heun(f, t0, y0, tf, h):    return _integrar(p_heun, f, t0, y0, tf, h)
def pm(f, t0, y0, tf, h):      return _integrar(p_pm, f, t0, y0, tf, h)
def ralston(f, t0, y0, tf, h): return _integrar(p_ralston, f, t0, y0, tf, h)
def rk4(f, t0, y0, tf, h):     return _integrar(p_rk4, f, t0, y0, tf, h)


def heun_iter(f, t0, y0, tf, h, es=None, itmax=15):
    """Heun con corrector iterado: itmax iteraciones o hasta |ea| <= es (%). Devuelve t, y, iteraciones."""
    t = nodos(t0, tf, h); y = np.zeros(len(t)); y[0] = y0; its = []
    for i in range(len(t) - 1):
        k1 = f(t[i], y[i]); yn = y[i] + h * k1
        for j in range(itmax):
            nuevo = y[i] + h * (k1 + f(t[i + 1], yn)) / 2
            ea = abs((nuevo - yn) / nuevo) * 100
            yn = nuevo
            if es is not None and ea <= es:
                break
        y[i + 1] = yn; its.append(j + 1)
    return t, y, its


def referencia(f, t0, y0, t_eval, **kw):
    """Solución de referencia con solve_ivp (DOP853, tolerancias 1e-12)."""
    s = solve_ivp(f, (t0, t_eval[-1]), np.atleast_1d(np.asarray(y0, float)), t_eval=t_eval,
                  method="DOP853", rtol=1e-12, atol=1e-12, **kw)
    assert s.success
    return s.y[0] if np.ndim(y0) == 0 else s.y.T


def et(v, vt):
    return abs((vt - v) / vt) * 100


# ------------------------------------------------------------------ texto
def tabla(cols, d=6, titulo=None):
    """cols = [(encabezado, valores)] -> arreglo LaTeX en columnas."""
    n = len(cols[0][1])
    out = [r"\[\begin{array}{" + "r" * len(cols) + "}", " & ".join(h for h, _ in cols) + r"\\ \hline"]
    for i in range(n):
        out.append(" & ".join(v if isinstance(v, str) else num(v, d) for v in (c[1][i] for c in cols)) + r"\\")
    out.append(r"\end{array}\]")
    return "\n".join(out)


def tabla_err(t, aprox, exacta, nt="t", d=6, err=True):
    """Tabla con aproximaciones (aprox = [(nombre en texto, valores)]), valor exacto y |error| de cada una."""
    cols = [(nt, t)] + [(r"\text{" + nom + "}", v) for nom, v in aprox]
    if exacta is not None:
        cols.append((r"\text{Exacta}", exacta))
        if err:
            for nom, v in aprox:
                cols.append((r"|E|_{\text{" + nom + "}}" if len(aprox) > 1 else r"|E|", [sig(abs(a - b), 3) for a, b in zip(v, exacta)]))
    return tabla(cols, d)


def pasos_euler(f, t0, y0, h, n, nt="t", ny="y", d=6):
    """Pasos de Euler en ecuaciones."""
    t, y = t0, y0; L = []
    for i in range(n):
        s = f(t, y); yn = y + h * s
        L.append(rf"{ny}_{{{i+1}}}&={num(y,d)}+({num(h,6)})({num(s,d)})={num(yn,d)}\qquad({nt}_{{{i+1}}}={num(t+h,6)})")
        t, y = t + h, yn
    return r"\[\begin{aligned}" + r"\\ ".join(L) + r"\end{aligned}\]"


def pasos_heun(f, t0, y0, h, n, nt="t", ny="y", d=6):
    t, y = t0, y0; L = []
    for i in range(n):
        k1 = f(t, y); y0p = y + h * k1; k2 = f(t + h, y0p); yn = y + h * (k1 + k2) / 2
        L.append(rf"&k_1=f({num(t,6)},\,{num(y,d)})={num(k1,d)},\qquad {ny}^0_{{{i+1}}}={num(y,d)}+({num(h,6)})({num(k1,d)})={num(y0p,d)}\\ "
                 rf"&k_2=f({num(t+h,6)},\,{num(y0p,d)})={num(k2,d)}\\ "
                 rf"&{ny}_{{{i+1}}}={num(y,d)}+\frac{{{num(k1,d)}+({num(k2,d)})}}{{2}}({num(h,6)})={num(yn,d)}")
        t, y = t + h, yn
    return r"\[\begin{aligned}" + r"\\[4pt] ".join(L) + r"\end{aligned}\]"


def pasos_pm(f, t0, y0, h, n, nt="t", ny="y", d=6):
    t, y = t0, y0; L = []
    for i in range(n):
        k1 = f(t, y); ym = y + h / 2 * k1; k2 = f(t + h / 2, ym); yn = y + h * k2
        L.append(rf"&k_1=f({num(t,6)},\,{num(y,d)})={num(k1,d)},\qquad {ny}_{{{i}+1/2}}={num(y,d)}+({num(h/2,6)})({num(k1,d)})={num(ym,d)}\\ "
                 rf"&k_2=f({num(t+h/2,6)},\,{num(ym,d)})={num(k2,d)}\\ "
                 rf"&{ny}_{{{i+1}}}={num(y,d)}+({num(h,6)})({num(k2,d)})={num(yn,d)}")
        t, y = t + h, yn
    return r"\[\begin{aligned}" + r"\\[4pt] ".join(L) + r"\end{aligned}\]"


def pasos_ralston(f, t0, y0, h, n, nt="t", ny="y", d=6):
    t, y = t0, y0; L = []
    for i in range(n):
        k1 = f(t, y); yq = y + 0.75 * h * k1; k2 = f(t + 0.75 * h, yq); yn = y + h * (k1 + 2 * k2) / 3
        L.append(rf"&k_1={num(k1,d)},\qquad k_2=f({num(t+0.75*h,6)},\,{num(yq,d)})={num(k2,d)}\\ "
                 rf"&{ny}_{{{i+1}}}={num(y,d)}+\left(\tfrac13({num(k1,d)})+\tfrac23({num(k2,d)})\right)({num(h,6)})={num(yn,d)}")
        t, y = t + h, yn
    return r"\[\begin{aligned}" + r"\\[4pt] ".join(L) + r"\end{aligned}\]"


def pasos_rk4(f, t0, y0, h, n, nt="t", ny="y", d=6):
    t, y = t0, y0; L = []
    for i in range(n):
        k1 = f(t, y); k2 = f(t + h / 2, y + h / 2 * k1); k3 = f(t + h / 2, y + h / 2 * k2); k4 = f(t + h, y + h * k3)
        yn = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        L.append(rf"&{nt}_{{{i}}}={num(t,6)}:\quad k_1={num(k1,d)},\quad k_2={num(k2,d)},\quad k_3={num(k3,d)},\quad k_4={num(k4,d)}\\ "
                 rf"&{ny}_{{{i+1}}}={num(y,d)}+\tfrac{{{num(h,6)}}}{{6}}\left[{num(k1,d)}+2({num(k2,d)})+2({num(k3,d)})+{nf(k4,d)}\right]={num(yn,d)}")
        t, y = t + h, yn
    return r"\[\begin{aligned}" + r"\\[4pt] ".join(L) + r"\end{aligned}\]"


def paso_rk4_sistema(f, t, y, h, nombres, d=6):
    """Un paso de RK4 para un sistema, con todas las pendientes."""
    y = np.asarray(y, float)
    k1 = np.asarray(f(t, y)); y2 = y + h / 2 * k1; k2 = np.asarray(f(t + h / 2, y2))
    y3 = y + h / 2 * k2; k3 = np.asarray(f(t + h / 2, y3)); y4 = y + h * k3; k4 = np.asarray(f(t + h, y4))
    yn = y + h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
    v = lambda a: "(" + ",\\ ".join(num(x, d) for x in a) + ")"
    L = [rf"&\mathbf k_1=\mathbf f({num(t,6)},\ {v(y)})={v(k1)}",
         rf"&\mathbf y+\tfrac h2\mathbf k_1={v(y2)}\ \Rightarrow\ \mathbf k_2={v(k2)}",
         rf"&\mathbf y+\tfrac h2\mathbf k_2={v(y3)}\ \Rightarrow\ \mathbf k_3={v(k3)}",
         rf"&\mathbf y+h\mathbf k_3={v(y4)}\ \Rightarrow\ \mathbf k_4={v(k4)}",
         rf"&({','.join(nombres)})_{{\text{{nuevo}}}}=\mathbf y+\tfrac h6(\mathbf k_1+2\mathbf k_2+2\mathbf k_3+\mathbf k_4)={v(yn)}"]
    return r"\[\begin{aligned}" + r"\\ ".join(L) + r"\end{aligned}\]", yn


def paso_euler_sistema(f, t, y, h, nombres, d=6):
    y = np.asarray(y, float); k = np.asarray(f(t, y)); yn = y + h * k
    v = lambda a: "(" + ",\\ ".join(num(x, d) for x in a) + ")"
    return rf"\[\mathbf f({num(t,6)},\ {v(y)})={v(k)},\qquad ({','.join(nombres)})_{{\text{{nuevo}}}}={v(y)}+{num(h,6)}{v(k)}={v(yn)}\]", yn
