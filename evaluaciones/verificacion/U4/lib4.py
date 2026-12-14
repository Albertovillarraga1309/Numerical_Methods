"""Utilidades para los bancos de la Unidad 4 (regresión e interpolación).
Todas las cifras de las soluciones se calculan aquí con NumPy."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "U3"))
from lib import num, sig, bmat, vec   # mismos formatos que U3

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CH = "Chapra y Canale, 7.ª ed., "
BU = "Burden y Faires, \\emph{Numerical Analysis}, 9.ª ed., "
SA = "Sauer, \\emph{Numerical Analysis}, 2.ª ed., "


def nf(v, d=4):
    """Número con d decimales (sin ceros sobrantes), en paréntesis si es negativo."""
    s = num(v, d)
    return f"({s})" if s.startswith("-") else s


def datos(x, y, nx="x", ny="y", d=6):
    """Tabla horizontal de datos."""
    c = "c" * len(x)
    return (r"\[\begin{array}{c|" + c + "}" + nx + " & " + " & ".join(num(v, d) for v in x)
            + r"\\ \hline " + ny + " & " + " & ".join(num(v, d) for v in y) + r"\end{array}\]")


def tabla(cols, d=4, suma=True):
    """cols = [(encabezado, valores)]; agrega fila de sumas."""
    n = len(cols[0][1])
    out = [r"\[\begin{array}{" + "r" * len(cols) + "}", " & ".join(h for h, _ in cols) + r"\\ \hline"]
    for i in range(n):
        out.append(" & ".join(num(v[i], d) for _, v in cols) + r"\\")
    if suma:
        out.append(r"\hline " + " & ".join(r"\Sigma=" + num(np.sum(v), d) for _, v in cols))
    out.append(r"\end{array}\]")
    return "\n".join(out)


def lineal(x, y, nx="x", ny="y", d=4, tabla_completa=True):
    """Regresión lineal y=a0+a1 x paso a paso. Devuelve (texto, dict)."""
    x = np.array(x, float); y = np.array(y, float); n = len(x)
    Sx, Sy, Sxx, Sxy = x.sum(), y.sum(), (x * x).sum(), (x * y).sum()
    a1 = (n * Sxy - Sx * Sy) / (n * Sxx - Sx ** 2); a0 = Sy / n - a1 * Sx / n
    yh = a0 + a1 * x; St = ((y - y.mean()) ** 2).sum(); Sr = ((y - yh) ** 2).sum()
    sy = np.sqrt(St / (n - 1)); syx = np.sqrt(Sr / (n - 2)); r2 = 1 - Sr / St; r = np.sign(a1) * np.sqrt(r2)
    t = []
    if tabla_completa:
        t.append(tabla([(nx, x), (ny, y), (nx + "^2", x * x), (nx + ny, x * y)], d=d))
    t.append(rf"Con $n={n}$: $\sum {nx}_i={num(Sx,d)}$, $\sum {ny}_i={num(Sy,d)}$, $\sum {nx}_i^2={num(Sxx,d)}$, $\sum {nx}_i{ny}_i={num(Sxy,d)}$.")
    t.append(rf"""\[
a_1=\frac{{n\sum {nx}_i{ny}_i-\sum {nx}_i\sum {ny}_i}}{{n\sum {nx}_i^2-\left(\sum {nx}_i\right)^2}}
=\frac{{{n}({num(Sxy,d)})-({num(Sx,d)})({num(Sy,d)})}}{{{n}({num(Sxx,d)})-({num(Sx,d)})^2}}={num(a1,d+2)}
\]
\[
a_0=\bar {ny}-a_1\bar {nx}={num(Sy/n,d+2)}-{nf(a1,d+2)}({num(Sx/n,d+2)})={num(a0,d+2)}
\]""")
    t.append(rf"Recta: $\boxed{{{ny}={num(a0,d)}{'+' if a1>=0 else '-'}{num(abs(a1),d)}{nx}}}$.")
    t.append(rf"""\[
S_t=\sum({ny}_i-\bar {ny})^2={num(St,d)},\qquad S_r=\sum({ny}_i-a_0-a_1{nx}_i)^2={num(Sr,d)}
\]
\[
s_{{{ny}/{nx}}}=\sqrt{{\frac{{S_r}}{{n-2}}}}={num(syx,d)},\qquad r^2=\frac{{S_t-S_r}}{{S_t}}={num(r2,4)},\qquad r={num(r,4)}
\]""")
    return "\n".join(t), dict(a0=a0, a1=a1, St=St, Sr=Sr, syx=syx, sy=sy, r2=r2, r=r, n=n)


def polinomial(x, y, m, nx="x", ny="y", d=4):
    """Regresión polinomial de grado m con ecuaciones normales."""
    x = np.array(x, float); y = np.array(y, float); n = len(x)
    S = [np.sum(x ** k) for k in range(2 * m + 1)]
    A = np.array([[S[i + j] for j in range(m + 1)] for i in range(m + 1)])
    b = np.array([np.sum(x ** i * y) for i in range(m + 1)])
    a = np.linalg.solve(A, b)
    yh = sum(a[k] * x ** k for k in range(m + 1))
    St = ((y - y.mean()) ** 2).sum(); Sr = ((y - yh) ** 2).sum()
    syx = np.sqrt(Sr / (n - m - 1)); r2 = 1 - Sr / St
    sumas = ", ".join(rf"$\sum {nx}_i^{{{k}}}={num(S[k],d)}$" for k in range(1, 2 * m + 1))
    sumy = ", ".join(rf"$\sum {nx}_i^{{{k}}}{ny}_i={num(b[k],d)}$" if k else rf"$\sum {ny}_i={num(b[0],d)}$" for k in range(m + 1))
    pol = num(a[0], d) + "".join(("+" if a[k] >= 0 else "-") + num(abs(a[k]), d) + nx + (f"^{k}" if k > 1 else "") for k in range(1, m + 1))
    t = rf"""Sumas con $n={n}$: {sumas}; {sumy}.

Ecuaciones normales:
\[
{bmat(A,d)}\begin{{bmatrix}}{r"\\ ".join(f"a_{k}" for k in range(m+1))}\end{{bmatrix}}={vec(b,d)}
\]
Al resolver el sistema (por ejemplo, con eliminación de Gauss):
{coefs(a, d+2)}

Polinomio: $\boxed{{{ny}={pol}}}$.
\[
S_t={num(St,d)},\qquad S_r={num(Sr,d)}
\]
\[
s_{{{ny}/{nx}}}=\sqrt{{\frac{{S_r}}{{n-({m}+1)}}}}={num(syx,d)},\qquad r^2={num(r2,4)},\qquad r={num(np.sqrt(r2),4)}
\]"""
    return t, dict(a=a, St=St, Sr=Sr, syx=syx, r2=r2, pol=pol)


def multiple(X, y, nombres=("x_1", "x_2"), ny="y", d=4):
    """Regresión lineal múltiple y=a0+a1 x1+a2 x2+..."""
    X = np.array(X, float); y = np.array(y, float); n = len(y); p = X.shape[0]
    Z = np.column_stack([np.ones(n)] + list(X))
    A = Z.T @ Z; b = Z.T @ y; a = np.linalg.solve(A, b)
    St = ((y - y.mean()) ** 2).sum(); Sr = ((y - Z @ a) ** 2).sum()
    syx = np.sqrt(Sr / (n - p - 1)); r2 = 1 - Sr / St
    mod = num(a[0], d) + "".join(("+" if a[k + 1] >= 0 else "-") + num(abs(a[k + 1]), d) + nombres[k] for k in range(p))
    t = rf"""Con $n={n}$, las ecuaciones normales $[Z]^T[Z]\{{a\}}=[Z]^T\{{y\}}$ son
\[
{bmat(A,d)}\begin{{bmatrix}}{r"\\ ".join(f"a_{k}" for k in range(p+1))}\end{{bmatrix}}={vec(b,d)}
\]
(primera fila: $n$ y las sumas de cada variable; lado derecho: $\sum {ny}$ y las sumas de cada variable por ${ny}$).

Solución:
{coefs(a, d+2)}
es decir, $\boxed{{{ny}={mod}}}$.
\[
S_t={num(St,d)},\qquad S_r={num(Sr,d)}
\]
\[
s_{{{ny}/x}}=\sqrt{{\frac{{S_r}}{{n-{p+1}}}}}={num(syx,d)},\qquad r^2={num(r2,4)},\qquad r={num(np.sqrt(r2),4)}
\]"""
    return t, dict(a=a, St=St, Sr=Sr, syx=syx, r2=r2)


def coefs(a, d=6):
    """Coeficientes en dos columnas."""
    c = [f"a_{k}&={num(v, d)}" for k, v in enumerate(a)]
    filas = [" & ".join(c[i:i + 2]) for i in range(0, len(c), 2)]
    return r"\[\begin{aligned}" + r"\\ ".join(filas) + r"\end{aligned}\]"


def letras(i):
    s = ""; i += 1
    while i:
        i, r = divmod(i - 1, 26); s = chr(65 + r) + s
    return s


def escribir(EJ, banco, prefijo, titulo, niveles, nombre_script, excluidos=()):
    raiz = f"{RAIZ}/bancos/{banco}"
    os.makedirs(raiz, exist_ok=True)
    with open(f"{raiz}/ejercicios.tex", "w") as f:
        f.write("%!TEX encoding = UTF-8\n% Generado por verificacion/U4/" + nombre_script
                + "; no edite este archivo a mano: cambie el script y vuelva a ejecutarlo.\n")
        for i, (com, enun, fuente, sol) in enumerate(EJ):
            f.write(f"% {i+1}. {com}\n\\newcommand{{\\{prefijo}{letras(i)}}}{{%\n{enun}\n\\Fuente{{{fuente}}}\n"
                    f"\\begin{{solution}}\n{sol}\n\\end{{solution}}\n}}\n")
    with open(f"{raiz}/niveles.tex", "w") as f:
        f.write("%!TEX encoding = UTF-8\n% Niveles del banco: cada ejercicio está en un solo nivel.\n")
        f.write(f"\\TituloBanco{{{titulo}}}\n% Número de cada ejercicio = posición en esta lista\n\\EjerciciosBanco{{%\n")
        f.write("\n".join(f"  \\{prefijo}{letras(i)}" + ("," if i < len(EJ) - 1 else "") + f"% {i+1}" for i in range(len(EJ))) + "\n}\n")
        usados = []
        for niv, lst in niveles.items():
            f.write(f"\\NivelBanco{{{niv}}}{{{','.join(map(str, lst))}}}\n"); usados += lst
        assert sorted(usados) == list(range(1, len(EJ) + 1)), sorted(usados)
        f.write("\\ExcluidosBanco{" + ",".join(map(str, excluidos)) + "}\n")


def ejecutar(carpeta, archivo):
    """Ejecuta un programa de codigo/ y guarda su salida en <archivo>-salida.txt."""
    import subprocess
    r = subprocess.run([sys.executable, archivo], cwd=carpeta, capture_output=True, text=True, check=True)
    with open(os.path.join(carpeta, archivo.replace(".py", "-salida.txt")), "w") as f:
        f.write(r.stdout)
    return r.stdout
