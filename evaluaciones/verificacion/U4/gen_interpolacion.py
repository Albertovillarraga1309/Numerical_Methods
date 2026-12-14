"""Genera bancos/U4-interpolacion (ejercicios.tex y niveles.tex) y ejecuta los programas de codigo/.
Ejecutar: python3 verificacion/U4/gen_interpolacion.py
Todas las cifras de las soluciones se calculan aquí con NumPy (y se comparan con SciPy)."""
import numpy as np
from scipy.interpolate import CubicSpline
from lib4 import *
from interp import *

BANCO = "U4-interpolacion"
CARPETA = f"{RAIZ}/bancos/{BANCO}/codigo"
EJ = []
def ej(com, enun, fuente, sol):
    EJ.append((com, enun.strip(), fuente, sol.strip()))
def codigo(f):
    return r"\VerbatimInput[fontsize=\small,frame=single]{\RaizBanco bancos/" + BANCO + "/codigo/" + f + "}"
def salida(f):
    return r"\VerbatimInput[fontsize=\small,frame=lines,label=Salida]{\RaizBanco bancos/" + BANCO + "/codigo/" + f.replace(".py", "-salida.txt") + "}"
def et(v, vt):
    return abs((vt - v) / vt) * 100
def tabla_xy(x, y, nx="x", ny="f(x)", d=8):
    return datos([float(v) for v in x], [float(v) for v in y], nx, ny, d)
def comprueba_spline(x, y, f2, tipo="natural", dp=None):
    s = CubicSpline(x, y, bc_type="natural" if tipo == "natural" else ((1, dp[0]), (1, dp[1])))
    xx = np.linspace(x[0], x[-1], 101)
    assert np.allclose([spline_eval(x, y, f2, t) for t in xx], s(xx)), "trazador distinto de SciPy"

# Datos que se repiten
LOG = {8: 0.9030900, 9: 0.9542425, 11: 1.0413927, 12: 1.0791812}
X185 = np.array([1.6, 2, 2.5, 3.2, 4, 4.5]); Y185 = np.array([2, 8, 14, 15, 8, 2.])
X186 = np.array([1, 2, 3, 5, 7, 8.]); Y186 = np.array([3, 6, 19, 99, 291, 444.])
T185 = r"""\[\begin{array}{c|cccccc} x & 1.6 & 2 & 2.5 & 3.2 & 4 & 4.5\\ \hline f(x) & 2 & 8 & 14 & 15 & 8 & 2\end{array}\]"""
T186 = r"""\[\begin{array}{c|cccccc} x & 1 & 2 & 3 & 5 & 7 & 8\\ \hline f(x) & 3 & 6 & 19 & 99 & 291 & 444\end{array}\]"""
NOTA_LOG = " En el libro el enunciado dice «logaritmo natural», pero los datos son logaritmos en base 10; aquí se corrigió."

# ================================================================== BÁSICO
# 1. Chapra 18.1
def lin(x0, f0, x1, f1, x):
    return f0 + (f1 - f0) / (x1 - x0) * (x - x0)
va = lin(8, LOG[8], 12, LOG[12], 10); vb = lin(9, LOG[9], 11, LOG[11], 10)
ej("Chapra 18.1",
r"""
Estime el logaritmo en base 10 de 10 por medio de interpolación lineal.

a) Interpole entre $\log 8=0.9030900$ y $\log 12=1.0791812$.

b) Interpole entre $\log 9=0.9542425$ y $\log 11=1.0413927$.

Para cada interpolación calcule el error relativo porcentual con base en el valor verdadero.
""", CH + "problema 18.1, p. 408." + NOTA_LOG,
rf"""
Interpolación lineal: $f_1(x)=f(x_0)+\dfrac{{f(x_1)-f(x_0)}}{{x_1-x_0}}(x-x_0)$. Valor verdadero: $\log 10=1$.

a) $f_1(10)=0.9030900+\dfrac{{1.0791812-0.9030900}}{{12-8}}(10-8)={num(va,7)}$; \ $\varepsilon_t={num(et(va,1),2)}$~\%.

b) $f_1(10)=0.9542425+\dfrac{{1.0413927-0.9542425}}{{11-9}}(10-9)={num(vb,7)}$; \ $\varepsilon_t={num(et(vb,2),2)}$~\%.

El intervalo más pequeño da un error menor: la función es cóncava y la recta la aproxima mejor cuando los puntos están más cerca de $x=10$. Además, el error es por defecto (la cuerda queda por debajo de la curva).
""")

# 2. Chapra 18.2
x2 = [8, 9, 11]; y2 = [LOG[k] for k in x2]
tb2, F2 = tabla_dd(x2, y2, d=7)
v2 = F2[0, 0] + F2[0, 1] * 2 + F2[0, 2] * 2 * 1
ej("Chapra 18.2",
r"""
Ajuste un polinomio de interpolación de Newton de segundo grado para estimar $\log 10$ (base 10) con los datos $\log 8=0.9030900$, $\log 9=0.9542425$ y $\log 11=1.0413927$. Calcule el error relativo porcentual verdadero.
""", CH + "problema 18.2, p. 408 (datos del problema 18.1).",
r"Diferencias divididas:" + "\n" + tb2 + rf"""
$f_2(x)=b_0+b_1(x-8)+b_2(x-8)(x-9)$ con $b_0={num(F2[0,0],7)}$, $b_1={num(F2[0,1],7)}$, $b_2={num(F2[0,2],7)}$.
\[
f_2(10)={num(F2[0,0],7)}+{num(F2[0,1],7)}(2)+({num(F2[0,2],7)})(2)(1)={num(v2,7)}
\]
$\varepsilon_t={num(et(v2,1),3)}$~\%. El término cuadrático corrige la curvatura y el error baja mucho respecto a la interpolación lineal (0.49~\%).
""")

# 3. Burden 3.1 1a
x3 = np.array([0, 0.6, 0.9]); y3 = np.cos(x3)
P1 = lin(0, 1, 0.6, np.cos(0.6), 0.45); L3, P2 = lagrange_val(x3, y3, 0.45)
ej("Burden 3.1 1a",
r"""
Sea $f(x)=\cos x$ y los nodos $x_0=0$, $x_1=0.6$ y $x_2=0.9$. Construya los polinomios de interpolación de grado a lo sumo uno (con $x_0$, $x_1$) y a lo sumo dos para aproximar $f(0.45)$, y encuentre el error absoluto de cada aproximación. Use radianes.
""", BU + "ejercicio 1a del conjunto 3.1, p. 114.",
rf"""
Valores: $f(0)=1$, $f(0.6)={num(np.cos(.6),7)}$, $f(0.9)={num(np.cos(.9),7)}$. Valor exacto $\cos 0.45={num(np.cos(.45),7)}$.

Grado 1: $P_1(x)=\dfrac{{x-0.6}}{{0-0.6}}(1)+\dfrac{{x-0}}{{0.6-0}}({num(np.cos(.6),7)})$; \ $P_1(0.45)={num(P1,7)}$, \ error $={num(abs(np.cos(.45)-P1),7)}$.

Grado 2 (Lagrange):
""" + lagrange_texto(x3, y3, 0.45, d=7, nombre="P")[0] + rf"""
Error $=|{num(np.cos(.45),7)}-{num(P2,7)}|={num(abs(np.cos(.45)-P2),7)}$. El polinomio de grado 2 es unas {num(abs(np.cos(.45)-P1)/abs(np.cos(.45)-P2),0)} veces más exacto.
""")

# 4. Chapra 18.15
x4 = X185[-3:]; y4 = Y185[-3:]
A4 = np.vander(x4, 3, increasing=True); c4 = np.linalg.solve(A4, y4)
ej("Chapra 18.15",
r"""
Determine los coeficientes de la parábola $f(x)=a_0+a_1x+a_2x^2$ que pasa por los tres últimos puntos de la tabla
""" + T185 + r"""
planteando y resolviendo el sistema de ecuaciones lineales correspondiente. Compruebe el resultado en los tres puntos.
""", CH + "problema 18.15, p. 409 (datos del problema 18.5, p. 408).",
rf"""
Puntos: $(3.2,15)$, $(4,8)$, $(4.5,2)$. Cada punto da una ecuación $a_0+a_1x_i+a_2x_i^2=f(x_i)$:
\[
{bmat(A4,2)}\begin{{bmatrix}}a_0\\a_1\\a_2\end{{bmatrix}}={vec(y4)}
\]
(matriz de Vandermonde). Resolviendo: $a_0={num(c4[0])}$, $a_1={num(c4[1])}$, $a_2={num(c4[2])}$:
\[
\boxed{{f(x)={num(c4[0])}{"+" if c4[1]>=0 else "-"}{num(abs(c4[1]))}x{"+" if c4[2]>=0 else "-"}{num(abs(c4[2]))}x^2}}
\]
Comprobación: $f(3.2)={num(np.polyval(c4[::-1],3.2),6)}$, $f(4)={num(np.polyval(c4[::-1],4),6)}$, $f(4.5)={num(np.polyval(c4[::-1],4.5),6)}$.
""")

# 5. Burden 3.5 1 y 2
ej("Burden 3.5 1-2",
r"""
a) Determine el trazador cúbico natural $S$ que interpola los datos $f(0)=0$, $f(1)=1$ y $f(2)=2$.

b) Determine el trazador cúbico sujeto $s$ que interpola los mismos datos y cumple $s'(0)=s'(2)=1$.

c) ¿Qué concluye cuando los datos están sobre una recta?
""", BU + "ejercicios 1 y 2 del conjunto 3.5, p. 161 (y 20, p. 162).",
r"""
a) Natural: $f''(0)=f''(2)=0$. La ecuación del nodo interior $x_1=1$ ($h_0=h_1=1$) es
\[
1\cdot f''(0)+2(2)f''(1)+1\cdot f''(2)=\frac61(2-1)+\frac61(0-1)=0\ \Rightarrow\ f''(1)=0.
\]
Todas las segundas derivadas son cero, así que cada tramo es lineal: $S(x)=x$ en $[0,2]$.

b) Sujeto: las ecuaciones de los extremos son
\[
2f''_0+f''_1=6\left[\frac{1-0}{1}-1\right]=0,\qquad f''_1+2f''_2=6\left[1-\frac{2-1}{1}\right]=0,
\]
y la del nodo interior $f''_0+4f''_1+f''_2=0$. La única solución es $f''_0=f''_1=f''_2=0$, de modo que también $s(x)=x$.

c) Si los datos están sobre una recta (y, en el sujeto, las pendientes dadas son las de esa recta), los dos trazadores son la misma recta: un trazador cúbico reproduce exactamente un polinomio de grado 1.
""")

# 6. Burden 3.5 11
ej("Burden 3.5 11",
r"""
Un trazador cúbico natural $S$ en $[0,2]$ está definido por
\[
S(x)=\begin{cases}S_0(x)=1+2x-x^3, & 0\le x<1,\\ S_1(x)=2+b(x-1)+c(x-1)^2+d(x-1)^3, & 1\le x\le 2.\end{cases}
\]
Encuentre $b$, $c$ y $d$. Justifique cada condición que use.
""", BU + "ejercicio 11 del conjunto 3.5, p. 162.",
r"""
Condiciones en $x=1$ (continuidad de $S$, $S'$ y $S''$) y condición natural en $x=2$:

$S_0(1)=1+2-1=2=S_1(1)$: se cumple (por eso el término independiente de $S_1$ es 2).

$S_0'(x)=2-3x^2\Rightarrow S_0'(1)=-1$; \ $S_1'(1)=b\ \Rightarrow\ \boxed{b=-1}$.

$S_0''(x)=-6x\Rightarrow S_0''(1)=-6$; \ $S_1''(1)=2c\ \Rightarrow\ \boxed{c=-3}$.

Natural: $S_1''(2)=2c+6d(2-1)=0\ \Rightarrow\ -6+6d=0\ \Rightarrow\ \boxed{d=1}$.

Además $S_0''(0)=0$, como exige el trazador natural. Entonces $S_1(x)=2-(x-1)-3(x-1)^2+(x-1)^3$.
""")

# ================================================================== INTERMEDIO
# 7. Chapra 18.5
o7 = [2, 3, 1, 4, 0, 5]; x7 = X185[o7]; y7 = Y185[o7]
tb7, F7 = tabla_dd(x7, y7, d=5)
r7 = newton_terminos(x7, F7, 2.8, [1, 2, 3])
ej("Chapra 18.5",
r"""
Dados los datos
""" + T185 + r"""
a) Calcule $f(2.8)$ con polinomios de interpolación de Newton de grados 1 a 3. Elija la secuencia de puntos más apropiada para obtener la mayor exactitud posible.

b) Estime el error de cada predicción con la fórmula $R_n\approx f[x_{n+1},x_n,\dots,x_0](x-x_0)(x-x_1)\cdots(x-x_n)$.
""", CH + "problema 18.5, p. 408 (el inciso b se refiere a la ecuación 18.18).",
rf"""
Se ordenan los puntos por cercanía a $x=2.8$: $2.5,\ 3.2,\ 2,\ 4,\ 1.6,\ 4.5$ (centrados alrededor del valor buscado).
""" + tb7 + r"""
\[
f_n(2.8)=f_{n-1}(2.8)+b_n(2.8-x_0)\cdots(2.8-x_{n-1})
\]
\[
\begin{array}{cccc}
n & \text{Puntos} & f_n(2.8) & R_n\approx\text{término siguiente}\\ \hline
""" + r"\\ ".join(f"{n} & {', '.join(num(v,6) for v in x7[:n+1])} & {num(v,5)} & {num(R,5)}" for n, v, R in r7) + r"""
\end{array}
\]
Los errores estimados son pequeños y oscilan en signo; la mejor estimación es $f_3(2.8)\approx""" + num(r7[2][1], 4) + r"""$, cuya incertidumbre ronda $\pm""" + num(abs(r7[2][2]), 2) + r"""$.
""")

# 8. Chapra 18.6
o8 = [2, 3, 1, 4, 0, 5]; x8 = X186[o8]; y8 = Y186[o8]
tb8, F8 = tabla_dd(x8, y8, d=5)
r8 = newton_terminos(x8, F8, 4, [1, 2, 3, 4])
ej("Chapra 18.6",
r"""
Dados los datos
""" + T186 + r"""
calcule $f(4)$ con polinomios de interpolación de Newton de grados 1 a 4. Elija los puntos base para obtener buena exactitud. ¿Qué indican los resultados sobre el grado del polinomio que generó los datos?
""", CH + "problema 18.6, p. 408.",
r"Puntos ordenados por cercanía a $x=4$: $3,\ 5,\ 2,\ 7,\ 1,\ 8$." + "\n" + tb8 + r"""
\[
\begin{array}{ccc}
n & f_n(4) & \text{término siguiente}\\ \hline
""" + r"\\ ".join(f"{n} & {num(v,4)} & {num(R,4)}" for n, v, R in r8) + r"""
\end{array}
\]
Las diferencias divididas de tercer orden son todas iguales a 1 y las de cuarto y quinto orden son cero: los datos provienen de un polinomio cúbico (de hecho $f(x)=x^3-x^2-x+4$). Por eso $f_3(4)=f_4(4)=48$ es exacto.
""")

# 9. Burden 3.1 5a y 7a
x9 = np.array([8.1, 8.3, 8.6, 8.7]); y9 = np.array([16.94410, 17.56492, 18.50515, 18.82091]); xe = 8.4
ex9 = xe * np.log(xe)
_, v91 = lagrange_val([8.3, 8.6], [17.56492, 18.50515], xe)
t92, v92 = lagrange_texto([8.3, 8.6, 8.7], [17.56492, 18.50515, 18.82091], xe, d=6, nombre="P")
_, v93 = lagrange_val(x9, y9, xe)
cota1 = 1 / (2 * 8.3) * abs((xe - 8.3) * (xe - 8.6)); cota2 = 1 / (6 * 8.3 ** 2) * abs((xe - 8.3) * (xe - 8.6) * (xe - 8.7))
ej("Burden 3.1 5a, 7a",
r"""
Se tienen los datos $f(8.1)=16.94410$, $f(8.3)=17.56492$, $f(8.6)=18.50515$ y $f(8.7)=18.82091$.

a) Use polinomios de interpolación de Lagrange de grados uno, dos y tres, con los nodos más adecuados, para aproximar $f(8.4)$.

b) Los datos se generaron con $f(x)=x\ln x$. Use la fórmula del error de interpolación,
\[
f(x)-P_n(x)=\frac{f^{(n+1)}(\xi)}{(n+1)!}(x-x_0)\cdots(x-x_n),
\]
para hallar una cota del error en los casos $n=1$ y $n=2$, y compárela con el error real.
""", BU + "ejercicios 5a y 7a del conjunto 3.1, p. 115.",
rf"""
a) Grado 1 con $8.3$ y $8.6$ (encierran a $8.4$): $P_1(8.4)={num(v91,6)}$.

Grado 2 con $8.3$, $8.6$ y $8.7$:
""" + t92 + rf"""
Grado 3 con los cuatro nodos: $P_3(8.4)={num(v93,6)}$.

b) $f(8.4)=8.4\ln 8.4={num(ex9,6)}$. Derivadas: $f''(x)=1/x$, $f'''(x)=-1/x^2$, decrecientes en valor absoluto, así que el máximo está en el nodo menor ($8.3$).

$n=1$: $|E|\le\dfrac{{1/8.3}}{{2}}|(8.4-8.3)(8.4-8.6)|={sig(cota1,4)}$; error real $={sig(abs(ex9-v91),4)}$.

$n=2$: $|E|\le\dfrac{{1/8.3^2}}{{6}}|(0.1)(-0.2)(-0.3)|={sig(cota2,4)}$; error real $={sig(abs(ex9-v92),4)}$.

En los dos casos el error real es menor que la cota, como debe ser. Con $n=2$ el error es tan pequeño que queda al nivel del redondeo de los datos (5 decimales).
""")

# 10. Chapra 18.13 trazadores cuadráticos (forma a_i x^2 + b_i x + c_i, a_1 = 0)
x10 = X185[:5]; y10 = Y185[:5]; n10 = 4
M = np.zeros((3 * n10, 3 * n10)); r = np.zeros(3 * n10); k = 0
for i in range(n10):                       # cada tramo pasa por sus dos extremos
    for xx, yy in [(x10[i], y10[i]), (x10[i + 1], y10[i + 1])]:
        M[k, 3 * i:3 * i + 3] = [xx ** 2, xx, 1]; r[k] = yy; k += 1
for i in range(1, n10):                    # derivada continua en nodos interiores
    M[k, 3 * (i - 1):3 * (i - 1) + 2] = [2 * x10[i], 1]; M[k, 3 * i:3 * i + 2] = [-2 * x10[i], -1]; k += 1
M[k, 0] = 1                                # a_1 = 0
cq = np.linalg.solve(M, r).reshape(n10, 3)
def q(xv):
    i = min(max(np.searchsorted(x10, xv), 1), n10) - 1; return np.polyval(cq[i], xv), i
q34, i34 = q(3.4); q22, i22 = q(2.2)
ej("Chapra 18.13",
r"""
Desarrolle trazadores cuadráticos $f_i(x)=a_ix^2+b_ix+c_i$ para los cinco primeros puntos de la tabla
""" + T185 + r"""
y pronostique $f(3.4)$ y $f(2.2)$. Use la condición adicional $a_1=0$ (el primer tramo es una recta).
""", CH + "problema 18.13, p. 409 (datos del problema 18.5, p. 408).",
rf"""
Hay 4 intervalos y $3\cdot4=12$ incógnitas. Condiciones: 8 ecuaciones de paso por los extremos de cada tramo, 3 de continuidad de la primera derivada en los nodos interiores ($2a_{{i}}x_i+b_{{i}}=2a_{{i+1}}x_i+b_{{i+1}}$) y $a_1=0$. Resolviendo el sistema de $12\times12$:
\[
\begin{{array}}{{cc|rrr}}
\text{{Tramo}} & \text{{Intervalo}} & a_i & b_i & c_i\\ \hline
""" + r"\\ ".join(f"{i+1} & [{num(x10[i])},\\,{num(x10[i+1])}] & {num(cq[i,0])} & {num(cq[i,1])} & {num(cq[i,2])}" for i in range(n10)) + rf"""
\end{{array}}
\]
$f(3.4)$ está en el tramo {i34+1}: $f(3.4)={num(cq[i34,0])}(3.4)^2{"+" if cq[i34,1]>=0 else "-"}{num(abs(cq[i34,1]))}(3.4){"+" if cq[i34,2]>=0 else "-"}{num(abs(cq[i34,2]))}=\boxed{{{num(q34)}}}$.

$f(2.2)$ está en el tramo {i22+1}: $f(2.2)=\boxed{{{num(q22)}}}$.

Observación: con $a_1=0$ el primer tramo es una recta y los demás heredan esa pendiente; los trazadores cuadráticos pueden oscilar entre nodos, por eso en la práctica se prefieren los cúbicos.
""")

# 11. Burden 3.5 3d y 5d
x11 = np.array([0.1, 0.2, 0.3, 0.4]); y11 = np.array([-0.62049958, -0.28398668, 0.00660095, 0.24842440])
ts11, f211 = spline_texto(x11, y11); comprueba_spline(x11, y11, f211)
fx = lambda x: x * np.cos(x) - 2 * x ** 2 + 3 * x - 1
fpx = lambda x: np.cos(x) - x * np.sin(x) - 4 * x + 3
s11 = spline_eval(x11, y11, f211, 0.25); sp11 = spline_eval(x11, y11, f211, 0.25, 1)
ej("Burden 3.5 3d, 5d",
r"""
a) Construya el trazador cúbico natural para los datos
""" + tabla_xy(x11, y11) + r"""
b) Los datos se generaron con $f(x)=x\cos x-2x^2+3x-1$. Use el trazador para aproximar $f(0.25)$ y $f'(0.25)$, y calcule los errores reales.
""", BU + "ejercicios 3d y 5d del conjunto 3.5, p. 161.",
"a) " + ts11 + rf"""

En el tramo $[0.2,0.3]$ (ecuación 18.36 de Chapra):
\[
f_2(x)={ec_tramo(x11, y11, f211, 2, d=6)}
\]
b) $f_2(0.25)={num(s11,7)}$; exacto $f(0.25)={num(fx(.25),7)}$; error $={sig(abs(s11-fx(.25)),3)}$.

Derivando el tramo: $f_2'(0.25)={num(sp11,6)}$; exacto $f'(0.25)=\cos0.25-0.25\sin0.25-4(0.25)+3={num(fpx(.25),6)}$; error $={sig(abs(sp11-fpx(.25)),3)}$.

La derivada se aproxima peor que la función, lo cual es usual en interpolación.
""")

# 12. Burden 3.5 12
ej("Burden 3.5 12",
r"""
Un trazador cúbico sujeto $s$ de una función $f$ está definido en $[1,3]$ por
\[
s(x)=\begin{cases}s_0(x)=3(x-1)+2(x-1)^2-(x-1)^3, & 1\le x<2,\\ s_1(x)=a+b(x-2)+c(x-2)^2+d(x-2)^3, & 2\le x\le 3.\end{cases}
\]
Si $f'(1)=f'(3)$, encuentre $a$, $b$, $c$ y $d$.
""", BU + "ejercicio 12 del conjunto 3.5, p. 162.",
r"""
En $x=2$: $s_0(2)=3+2-1=4\Rightarrow a=4$.

$s_0'(x)=3+4(x-1)-3(x-1)^2\Rightarrow s_0'(2)=3+4-3=4\Rightarrow b=4$.

$s_0''(x)=4-6(x-1)\Rightarrow s_0''(2)=-2=2c\Rightarrow c=-1$.

Condición sujeta: $s'(1)=f'(1)$ y $s'(3)=f'(3)$, y como $f'(1)=f'(3)$, se exige $s_1'(3)=s_0'(1)=3$:
\[
s_1'(3)=b+2c(1)+3d(1)^2=4-2+3d=3\ \Rightarrow\ d=\tfrac13.
\]
\[
\boxed{a=4,\quad b=4,\quad c=-1,\quad d=\tfrac13}
\]
""")

# ================================================================== AVANZADO
# 13. Chapra 18.14
ts13, f213 = spline_texto(X186, Y186); comprueba_spline(X186, Y186, f213)
s4 = spline_eval(X186, Y186, f213, 4); s25 = spline_eval(X186, Y186, f213, 2.5)
ej("Chapra 18.14",
r"""
Obtenga el trazador cúbico natural para los datos
""" + T186 + r"""
a) Pronostique $f(4)$ y $f(2.5)$. b) Verifique que los tramos vecinos $f_2$ y $f_3$ valen 19 en $x=3$. c) Compare con el valor del polinomio cúbico que generó los datos, $f(x)=x^3-x^2-x+4$, y explique la diferencia.
""", CH + "problema 18.14, p. 409 (datos del problema 18.6, p. 408).",
ts13 + rf"""

a) $f(4)$ está en $[3,5]$: $f_3(x)={ec_tramo(X186, Y186, f213, 3, d=5)}$, así que $f_3(4)=\boxed{{{num(s4,4)}}}$.

$f(2.5)$ está en $[2,3]$: $f_2(x)={ec_tramo(X186, Y186, f213, 2, d=5)}$, $f_2(2.5)=\boxed{{{num(s25,4)}}}$.

b) En $x=3$, en $f_2$ los términos con $(3-x)$ se anulan y queda $\left[\dfrac{{19}}{{1}}-\dfrac{{f''(3)(1)}}{{6}}\right](1)+\dfrac{{f''(3)}}{{6}}(1)^3=19$; en $f_3$ se anulan los términos con $(x-3)$ y queda $\dfrac{{f''(3)}}{{12}}(2)^3+\left[\dfrac{{19}}{{2}}-\dfrac{{2f''(3)}}{{6}}\right](2)=19$.

c) Valores verdaderos: $f(4)=48$ y $f(2.5)={num(2.5**3-2.5**2-2.5+4,4)}$. El trazador natural no reproduce el cúbico porque impone $f''=0$ en los extremos, mientras que el polinomio tiene $f''(1)=4$ y $f''(8)=46$. El error es mayor cerca de los extremos.
""")

# 14. Burden 3.5 7d y 9d
ts14, f214 = spline_texto(x11, y11, "sujeto", 3.58502082, 2.16529366); comprueba_spline(x11, y11, f214, "sujeto", (3.58502082, 2.16529366))
s14 = spline_eval(x11, y11, f214, 0.25); sp14 = spline_eval(x11, y11, f214, 0.25, 1)
ej("Burden 3.5 7d, 9d",
r"""
Construya el trazador cúbico sujeto para los datos
""" + tabla_xy(x11, y11) + r"""
sabiendo que $f'(0.1)=3.58502082$ y $f'(0.4)=2.16529366$. Use el trazador para aproximar $f(0.25)$ y $f'(0.25)$, donde $f(x)=x\cos x-2x^2+3x-1$, calcule los errores reales y compárelos con los del trazador natural ($f(0.25)\approx""" + num(s11, 6) + r"""$, $f'(0.25)\approx""" + num(sp11, 5) + r"""$).
""", BU + "ejercicios 7d y 9d del conjunto 3.5, pp. 161--162.",
ts14 + rf"""

Tramo $[0.2,0.3]$: $f_2(x)={ec_tramo(x11, y11, f214, 2, d=6)}$.

$f_2(0.25)={num(s14,7)}$ (error ${sig(abs(s14-fx(.25)),3)}$); \ $f_2'(0.25)={num(sp14,6)}$ (error ${sig(abs(sp14-fpx(.25)),3)}$).

Natural: errores ${sig(abs(s11-fx(.25)),3)}$ y ${sig(abs(sp11-fpx(.25)),3)}$. El trazador sujeto es más exacto porque usa la información correcta de la pendiente en los extremos; el natural impone $f''=0$, que no se cumple para esta función ($f''(0.1)={num(-2*np.sin(.1)-.1*np.cos(.1)-4,3)}$).
""")

# 15. Chapra 18.12
xs15 = np.array([0, 1, 2, 3, 4, 5.]); fs15 = xs15 ** 2 / (1 + xs15 ** 2); xv = np.sqrt(0.85 / 0.15)
# b) cúbica de x versus y con los 4 puntos más cercanos a 0.85 (x = 2,3,4,5)
yb, xb = fs15[2:6], xs15[2:6]; Lb, vb15 = lagrange_val(yb, xb, 0.85)
# c) cuadrática con x = 2,3,4 y fórmula cuadrática
cc = np.polyfit(xs15[2:5], fs15[2:5], 2); a_, b_, c_ = cc[0], cc[1], cc[2] - 0.85
rc = [(-b_ + s * np.sqrt(b_ ** 2 - 4 * a_ * c_)) / (2 * a_) for s in (1, -1)]; xc = [v for v in rc if 2 <= v <= 4][0]
# d) cúbica con x = 2..5 y bisección
cd = np.polyfit(xs15[2:6], fs15[2:6], 3); g = lambda t: np.polyval(cd, t) - 0.85
lo, hi = 2.0, 3.0
for _ in range(60):
    mid = (lo + hi) / 2
    if g(lo) * g(mid) <= 0: hi = mid
    else: lo = mid
xd = (lo + hi) / 2
ej("Chapra 18.12",
r"""
Use interpolación inversa para determinar el valor de $x$ que corresponde a $f(x)=0.85$, con los datos
\[
\begin{array}{c|cccccc} x & 0 & 1 & 2 & 3 & 4 & 5\\ \hline f(x) & 0 & 0.5 & 0.8 & 0.9 & 0.941176 & 0.961538\end{array}
\]
generados con $f(x)=x^2/(1+x^2)$.

a) Determine analíticamente el valor correcto.

b) Use interpolación cúbica de $x$ versus $y$.

c) Use interpolación inversa con interpolación cuadrática y la fórmula cuadrática.

d) Use interpolación inversa con interpolación cúbica y bisección.

Para b) a d) calcule el error relativo porcentual verdadero.
""", CH + "problema 18.12, pp. 408--409.",
rf"""
a) $\dfrac{{x^2}}{{1+x^2}}=0.85\Rightarrow x^2=\dfrac{{0.85}}{{0.15}}\Rightarrow x=\sqrt{{5.6667}}={num(xv,6)}$.

b) Se intercambian los papeles: $x$ como función de $y$, con los 4 puntos más cercanos ($x=2,3,4,5$) y Lagrange en $y=0.85$: $x\approx{num(vb15,5)}$, \ $\varepsilon_t={num(et(vb15,xv),2)}$~\%. Es poco exacto porque $x(y)$ crece muy rápido cerca de $y=1$ y un polinomio la aproxima mal.

c) Parábola $f_2(x)=a x^2+bx+c$ por $x=2,3,4$: $f_2(x)={num(cc[0],6)}x^2+{num(cc[1],6)}x+({num(cc[2],6)})$. Se resuelve $f_2(x)=0.85$:
\[
x=\frac{{-b\pm\sqrt{{b^2-4a(c-0.85)}}}}{{2a}}\ \Rightarrow\ x={num(rc[0],5)}\ \text{{o}}\ x={num(rc[1],5)}.
\]
La raíz en $[2,4]$ es $x={num(xc,5)}$, \ $\varepsilon_t={num(et(xc,xv),2)}$~\%.

d) Cúbica de $f$ versus $x$ por $x=2,3,4,5$ y bisección de $f_3(x)-0.85=0$ en $[2,3]$ (porque $f(2)=0.8<0.85<0.9=f(3)$): $x={num(xd,5)}$, \ $\varepsilon_t={num(et(xd,xv),2)}$~\%.

La interpolación inversa (interpolar $f(x)$ y luego buscar la raíz) es mucho mejor que interpolar $x(y)$ directamente.
""")

# 16. Burden 3.1 9
ej("Burden 3.1 9",
r"""
Sea $P_3(x)$ el polinomio de interpolación de los datos $(0,0)$, $(0.5,y)$, $(1,3)$ y $(2,2)$. El coeficiente de $x^3$ en $P_3(x)$ es $6$. Encuentre $y$.
""", BU + "ejercicio 9 del conjunto 3.1, p. 115.",
r"""
En la forma de Newton, $P_3(x)=b_0+b_1(x-x_0)+b_2(x-x_0)(x-x_1)+b_3(x-x_0)(x-x_1)(x-x_2)$; el coeficiente de $x^3$ es $b_3=f[x_0,x_1,x_2,x_3]$. Con $x_0=0$, $x_1=0.5$, $x_2=1$, $x_3=2$:
\[
f[0,0.5]=\frac{y-0}{0.5}=2y,\qquad f[0.5,1]=\frac{3-y}{0.5}=6-2y,\qquad f[1,2]=\frac{2-3}{1}=-1,
\]
\[
f[0,0.5,1]=\frac{(6-2y)-2y}{1}=6-4y,\qquad f[0.5,1,2]=\frac{-1-(6-2y)}{1.5}=\frac{2y-7}{1.5},
\]
\[
f[0,0.5,1,2]=\frac{\frac{2y-7}{1.5}-(6-4y)}{2}=6\ \Rightarrow\ \frac{2y-7}{1.5}=18-4y\ \Rightarrow\ 2y-7=27-6y\ \Rightarrow\ \boxed{y=4.25}.
\]
Comprobación: con $y=4.25$ se obtiene $P_3(x)=6x^3-""" + num(np.polyfit([0, .5, 1, 2], [0, 4.25, 3, 2], 3)[1] * -1, 4) + r"""x^2+""" + num(np.polyfit([0, .5, 1, 2], [0, 4.25, 3, 2], 3)[2], 4) + r"""x$.
""")
assert abs(np.polyfit([0, .5, 1, 2], [0, 4.25, 3, 2], 3)[0] - 6) < 1e-9

# 17. Burden 3.5 15
x17 = np.array([0, .25, .5, .75, 1.]); y17 = np.cos(np.pi * x17)
ts17, f217 = spline_texto(x17, y17); comprueba_spline(x17, y17, f217)
a17, b17, c17, d17 = spline_coefs(x17, y17, f217); h = 0.25
integ = sum(a17 * h + b17 * h ** 2 / 2 + c17 * h ** 3 / 3 + d17 * h ** 4 / 4)
dp = spline_eval(x17, y17, f217, 0.5, 1); dpp = spline_eval(x17, y17, f217, 0.5, 2)
ej("Burden 3.5 15",
r"""
Construya un trazador cúbico natural para aproximar $f(x)=\cos\pi x$ con los valores de $f$ en $x=0,\ 0.25,\ 0.5,\ 0.75$ y $1$. Integre el trazador en $[0,1]$ y compare con $\int_0^1\cos\pi x\,dx=0$. Use las derivadas del trazador para aproximar $f'(0.5)$ y $f''(0.5)$, y compárelas con los valores reales.
""", BU + "ejercicio 15 del conjunto 3.5, p. 162.",
r"Valores: $f=(1,\ 0.707107,\ 0,\ -0.707107,\ -1)$." + "\n\n" + ts17 + rf"""

Escribiendo cada tramo como $S_j(x)=a_j+b_j(x-x_j)+c_j(x-x_j)^2+d_j(x-x_j)^3$ (con $c_j=f''_j/2$, $d_j=\dfrac{{f''_{{j+1}}-f''_j}}{{6h}}$, $b_j=\dfrac{{f_{{j+1}}-f_j}}{{h}}-\dfrac{{h(2f''_j+f''_{{j+1}})}}{{6}}$):
\[
\begin{{array}}{{c|rrrr}}
j & a_j & b_j & c_j & d_j\\ \hline
""" + r"\\ ".join(f"{j} & {num(a17[j],6)} & {num(b17[j],6)} & {num(c17[j],6)} & {num(d17[j],6)}" for j in range(4)) + rf"""
\end{{array}}
\]
Integral: $\displaystyle\int_0^1S\,dx=\sum_j\left(a_jh+\frac{{b_jh^2}}{{2}}+\frac{{c_jh^3}}{{3}}+\frac{{d_jh^4}}{{4}}\right)={num(integ,6)}$, que coincide con el valor exacto 0 (por la simetría impar de los datos alrededor de $x=0.5$).

Derivadas: $S'(0.5)={num(dp,5)}$ frente a $f'(0.5)=-\pi=-3.14159$ (error ${num(abs(dp+np.pi),4)}$); \ $S''(0.5)={num(dpp,5)}$ frente a $f''(0.5)=-\pi^2\cos(\pi/2)=0$.
""")

# ================================================================== CÓDIGO
os.makedirs(CARPETA, exist_ok=True)
def programa(nombre, texto):
    with open(f"{CARPETA}/{nombre}", "w") as f:
        f.write(texto.lstrip())
    return ejecutar(CARPETA, nombre)

programa("U4-newton.py", r'''
# Polinomio de interpolación de Newton en diferencias divididas
# (Chapra, fig. 18.7; problemas 18.17 y 18.19)
import numpy as np


def newton_interp(x, y, xi):
    """Estimaciones de grado 0..n en xi y error aproximado de cada una."""
    n = len(x) - 1
    fdd = np.zeros((n + 1, n + 1))
    fdd[:, 0] = y
    for j in range(1, n + 1):                     # tabla de diferencias divididas
        for i in range(n - j + 1):
            fdd[i, j] = (fdd[i + 1, j - 1] - fdd[i, j - 1]) / (x[i + j] - x[i])
    yint = np.zeros(n + 1)
    ea = np.zeros(n)
    xterm = 1.0
    yint[0] = fdd[0, 0]
    for orden in range(1, n + 1):
        xterm *= (xi - x[orden - 1])
        yint2 = yint[orden - 1] + fdd[0, orden] * xterm
        ea[orden - 1] = yint2 - yint[orden - 1]   # error del grado anterior
        yint[orden] = yint2
    return yint, ea


# Problemas 18.1 a 18.3: log10(10) con x = 8, 9, 11, 12 (ordenados por cercanía a 10)
x = np.array([9, 11, 8, 12], dtype=float)
y = np.log10(x)
yint, ea = newton_interp(x, y, 10.0)
for n in range(len(x)):
    err = "" if n == len(x) - 1 else f"   error aprox. = {ea[n]:.7f}"
    et = abs(1 - yint[n]) * 100
    print(f"grado {n}: f(10) = {yint[n]:.7f}   et = {et:.4f} %{err}")
''')
ej("Chapra 18.17, 18.19",
r"""
Escriba en Python una función que implemente la interpolación con el polinomio de Newton en diferencias divididas: debe construir la tabla de diferencias divididas y devolver las estimaciones de grados $0,1,\dots,n$ en un punto, junto con el error aproximado de cada una (el término que agrega el grado siguiente). Pruébela estimando $\log_{10}10$ con los datos $\log 8=0.9030900$, $\log 9=0.9542425$, $\log 11=1.0413927$ y $\log 12=1.0791812$, ordenados según su cercanía a $x=10$.
""", CH + "problemas 18.17 y 18.19, p. 409 (fig. 18.7; datos del problema 18.1).",
codigo("U4-newton.py") + salida("U4-newton.py") + r"""
Los errores aproximados disminuyen al subir el grado y siguen bien al error verdadero. El orden de los puntos (9, 11, 8, 12) hace que cada grado use los puntos más cercanos a $x=10$. Con puntos repetidos en $x$ la división de la tabla sería entre cero: la función supone abscisas distintas.
""")

programa("U4-lagrange-tabla.py", r'''
# Búsqueda en tabla con interpolación de Lagrange (Chapra, problema 18.22)
import numpy as np


def lagrange(x, y, xi):
    """Polinomio de Lagrange que pasa por todos los puntos (x, y), evaluado en xi."""
    total = 0.0
    for i in range(len(x)):
        L = 1.0
        for j in range(len(x)):
            if j != i:
                L *= (xi - x[j]) / (x[i] - x[j])
        total += y[i] * L
    return total


def buscar_tabla(x, y, xi):
    """Cúbica con el intervalo de xi en el centro; cuadrática en los extremos."""
    if xi < x[0] or xi > x[-1]:
        raise ValueError(f"x = {xi} está fuera de la tabla [{x[0]}, {x[-1]}]")
    k = min(max(np.searchsorted(x, xi) - 1, 0), len(x) - 2)   # intervalo [x_k, x_k+1]
    if k == 0:
        idx = [0, 1, 2]                   # primer intervalo: cuadrática
    elif k == len(x) - 2:
        idx = [k - 1, k, k + 1]           # último intervalo: cuadrática
    else:
        idx = [k - 1, k, k + 1, k + 2]    # intervalo central de una cúbica
    return lagrange(x[idx], y[idx], xi)


x = np.arange(1, 11, dtype=float)
y = np.log(x)
for xi in [1.5, 4.5, 7.25, 9.5]:
    v = buscar_tabla(x, y, xi)
    e = abs(v - np.log(xi))
    print(f"ln({xi}) ~ {v:.6f}   exacto = {np.log(xi):.6f}   error = {e:.2e}")
try:
    buscar_tabla(x, y, 12)
except ValueError as e:
    print("Error:", e)
''')
ej("Chapra 18.22",
r"""
Una aplicación útil de la interpolación de Lagrange es la \emph{búsqueda en tabla}. Escriba en Python una función que reciba los arreglos $x$, $f(x)$ de una tabla y un valor $x_i$; que busque el intervalo donde está $x_i$ y lo interpole con un polinomio cúbico de Lagrange cuyo intervalo central sea el de $x_i$. En el primer y en el último intervalo use un polinomio cuadrático. Si $x_i$ está fuera de la tabla, la función debe avisar con un mensaje de error. Pruébela con $f(x)=\ln x$ para $x=1,2,\dots,10$.
""", CH + "problema 18.22, p. 409.",
codigo("U4-lagrange-tabla.py") + salida("U4-lagrange-tabla.py") + r"""
El error es mayor en el primer intervalo: allí se usa una cuadrática y la curvatura de $\ln x$ es la más fuerte. La función no extrapola, porque fuera de la tabla el error del polinomio crece sin control.
""")

programa("U4-trazador-cubico.py", r'''
# Trazador cúbico natural (Chapra, fig. 18.18; problemas 18.23 y 18.24)
import numpy as np
from scipy.interpolate import CubicSpline


def trazador_natural(x, y):
    """Segundas derivadas d2 con f''(x0) = f''(xn) = 0 (ec. 18.37 y Thomas)."""
    n = len(x) - 1
    h = np.diff(x)
    e = np.zeros(n - 1); f = np.zeros(n - 1); g = np.zeros(n - 1); r = np.zeros(n - 1)
    for i in range(1, n):                       # una ecuación por nodo interior
        e[i - 1] = h[i - 1]
        f[i - 1] = 2 * (h[i - 1] + h[i])
        g[i - 1] = h[i]
        r[i - 1] = 6 / h[i] * (y[i + 1] - y[i]) + 6 / h[i - 1] * (y[i - 1] - y[i])
    for k in range(1, n - 1):                   # algoritmo de Thomas
        m = e[k] / f[k - 1]
        f[k] -= m * g[k - 1]
        r[k] -= m * r[k - 1]
    d2 = np.zeros(n + 1)
    d2[n - 1] = r[-1] / f[-1]
    for k in range(n - 3, -1, -1):
        d2[k + 1] = (r[k] - g[k] * d2[k + 2]) / f[k]
    return d2


def evaluar(x, y, d2, xi):
    """Ecuación 18.36 en el intervalo [x_{i-1}, x_i] que contiene xi."""
    i = min(max(np.searchsorted(x, xi), 1), len(x) - 1)
    h = x[i] - x[i - 1]
    return (d2[i - 1] / (6 * h) * (x[i] - xi)**3
            + d2[i] / (6 * h) * (xi - x[i - 1])**3
            + (y[i - 1] / h - d2[i - 1] * h / 6) * (x[i] - xi)
            + (y[i] / h - d2[i] * h / 6) * (xi - x[i - 1]))


casos = {"Ejemplo 18.10": ([3, 4.5, 7, 9], [2.5, 1, 2.5, 0.5], 5.0),
         "Problema 18.5": ([1.6, 2, 2.5, 3.2, 4, 4.5], [2, 8, 14, 15, 8, 2], 2.25),
         "Problema 18.6": ([1, 2, 3, 5, 7, 8], [3, 6, 19, 99, 291, 444], 2.25)}
for nombre, (x, y, xi) in casos.items():
    x, y = np.array(x, float), np.array(y, float)
    d2 = trazador_natural(x, y)
    s = CubicSpline(x, y, bc_type="natural")
    v = evaluar(x, y, d2, xi)
    print(f"{nombre}: f({xi}) = {v:.6f}   SciPy: {float(s(xi)):.6f}")
''')
ej("Chapra 18.23, 18.24",
r"""
Escriba en Python un programa para la interpolación con trazadores cúbicos naturales: una función que plantee el sistema tridiagonal de las segundas derivadas en los nodos y lo resuelva con el algoritmo de Thomas, y otra que evalúe el trazador en un punto. Pruébelo con el ejemplo 18.10 del libro ($x=3,\ 4.5,\ 7,\ 9$; $f=2.5,\ 1,\ 2.5,\ 0.5$; $f(5)\approx1.1029$) y úselo para pronosticar $f(2.25)$ con los datos de los problemas 18.5 y 18.6:
""" + T185 + T186 + r"""
Compare con \texttt{scipy.interpolate.CubicSpline} usando la condición natural.
""", CH + "problemas 18.23 y 18.24, p. 409 (fig. 18.18; ejemplo 18.10).",
codigo("U4-trazador-cubico.py") + salida("U4-trazador-cubico.py") + r"""
El sistema es tridiagonal porque cada segunda derivada solo se relaciona con las de sus vecinos; Thomas lo resuelve con un número de operaciones proporcional a $n$. Ojo: \texttt{CubicSpline} usa por defecto la condición \emph{not-a-knot}, no la natural; hay que indicar \texttt{bc\_type="natural"} para comparar.
""")

programa("U4-runge.py", r'''
# Función de Runge: polinomio de interpolación frente a trazador cúbico
# (Chapra, problema 18.26)
import numpy as np
from scipy.interpolate import CubicSpline


def f(x):
    return 1 / (1 + 25 * x**2)


def newton_grados(x, y, xi):
    """Estimaciones de Newton de grado 0..n en xi."""
    n = len(x) - 1
    F = np.zeros((n + 1, n + 1)); F[:, 0] = y
    for j in range(1, n + 1):
        for i in range(n - j + 1):
            F[i, j] = (F[i + 1, j - 1] - F[i, j - 1]) / (x[i + j] - x[i])
    est, term = [F[0, 0]], 1.0
    for k in range(1, n + 1):
        term *= xi - x[k - 1]
        est.append(est[-1] + F[0, k] * term)
    return est


x5 = np.array([-1, -0.5, 0, 0.5, 1.0])
# c) f(0.8) con Newton de grado 1 a 4; puntos ordenados por cercanía a 0.8
orden = np.array([1, 0.5, 0, -0.5, -1.0])
est = newton_grados(orden, f(orden), 0.8)
print(f"f(0.8) exacto = {f(0.8):.6f}")
for k in range(1, 5):
    print(f"  Newton grado {k}: {est[k]:.6f}")
# b) y d) máximo error en [-1, 1] del polinomio de grado 4 y del trazador natural
xx = np.linspace(-1, 1, 2001)
p4 = np.polyfit(x5, f(x5), 4)
s = CubicSpline(x5, f(x5), bc_type="natural")
e4 = np.max(abs(np.polyval(p4, xx) - f(xx)))
print(f"Error máximo, polinomio de grado 4: {e4:.4f}")
print(f"Error máximo, trazador natural:     {np.max(np.abs(s(xx) - f(xx))):.4f}")
# Con 11 puntos el polinomio empeora y el trazador mejora
x11 = np.linspace(-1, 1, 11)
p10 = np.polyfit(x11, f(x11), 10)
s11 = CubicSpline(x11, f(x11), bc_type="natural")
print(f"11 puntos: polinomio {np.max(np.abs(np.polyval(p10, xx) - f(xx))):.4f}"
      f"   trazador {np.max(np.abs(s11(xx) - f(xx))):.4f}")
''')
ej("Chapra 18.26",
r"""
La función de Runge es $f(x)=\dfrac{1}{1+25x^2}$. Escriba un programa en Python que:

a) evalúe la función en $[-1,1]$;

b) construya el polinomio de interpolación de grado 4 con los puntos equiespaciados $x=-1,\ -0.5,\ 0,\ 0.5,\ 1$;

c) estime $f(0.8)$ con polinomios de Newton de grados 1 a 4 a partir de esos cinco puntos;

d) construya un trazador cúbico natural con los mismos cinco puntos;

e) compare el error máximo en $[-1,1]$ del polinomio y del trazador, con 5 y con 11 puntos equiespaciados. Explique los resultados (grafíquelos si es posible).
""", CH + "problema 18.26, p. 409.",
codigo("U4-runge.py") + salida("U4-runge.py") + r"""
Las estimaciones de $f(0.8)$ empeoran al subir el grado (incluso dan valores negativos), aunque se usan más puntos. Con puntos equiespaciados, al subir el grado el polinomio oscila cada vez más cerca de los extremos (fenómeno de Runge): con 11 puntos su error máximo crece. El trazador usa polinomios cúbicos por tramos y su error disminuye al agregar puntos. Por eso, para muchos datos, se prefieren los trazadores (o nodos de Chebyshev si se necesita un solo polinomio).
""")

programa("U4-gibas.py", r'''
# Trazador cúbico de la función de gibas (humps) (Chapra, problema 18.27)
import numpy as np
from scipy.interpolate import CubicSpline


def gibas(x):
    return 1 / ((x - 0.3)**2 + 0.01) + 1 / ((x - 0.9)**2 + 0.04) - 6


x = np.linspace(0, 1, 11)                      # datos a intervalos de 0.1
s_nat = CubicSpline(x, gibas(x), bc_type="natural")
s_nak = CubicSpline(x, gibas(x))               # not-a-knot (defecto de SciPy)
xx = np.linspace(0, 1, 1001)
for nombre, s in [("natural", s_nat), ("not-a-knot", s_nak)]:
    err = np.abs(s(xx) - gibas(xx))
    k = err.argmax()
    print(f"{nombre:11s}: error máx. = {err[k]:.3f} en x = {xx[k]:.3f}")
k = gibas(xx).argmax()
print(f"Máximo de la función: {gibas(xx)[k]:.3f} en x = {xx[k]:.3f}")
print(f"Máximo del trazador natural: {s_nat(xx).max():.3f}")
# Con paso 0.05 el error baja
x2 = np.linspace(0, 1, 21)
s2 = CubicSpline(x2, gibas(x2), bc_type="natural")
print(f"Paso 0.05: error máximo = {np.max(np.abs(s2(xx) - gibas(xx))):.3f}")
# Gráfica: plt.plot(xx, gibas(xx), xx, s_nat(xx), x, gibas(x), 'o')
''')
ej("Chapra 18.27",
r"""
La función de gibas (\emph{humps}) que usa MATLAB para demostrar sus capacidades numéricas es
\[
f(x)=\frac{1}{(x-0.3)^2+0.01}+\frac{1}{(x-0.9)^2+0.04}-6 .
\]
Tiene regiones planas y escarpadas en un rango corto de $x$. Escriba un programa en Python que genere valores de la función a intervalos de $0.1$ entre $x=0$ y $1$, los ajuste con un trazador cúbico y compare el ajuste con la función exacta (error máximo y dónde ocurre). ¿Qué pasa si el paso se reduce a $0.05$?
""", CH + "problema 18.27, p. 409.",
codigo("U4-gibas.py") + salida("U4-gibas.py") + r"""
El mayor error está en el pico estrecho cerca de $x=0.3$: con paso $0.1$ solo hay un dato cerca de la cima y el trazador no captura su altura. Reducir el paso a la mitad baja mucho el error. En zonas de cambio rápido hacen falta más datos (o nodos no uniformes, concentrados donde la función cambia).
""")

# ================================================================== APLICACIÓN
# 23. Chapra 18.28
T = np.array([0, 8, 16, 24, 32, 40.]); O = np.array([14.621, 11.843, 9.870, 8.418, 7.305, 6.413])
ol = lin(24, 8.418, 32, 7.305, 27)
o23 = [3, 4, 2, 5, 1, 0]; F23 = difdiv(T[o23], O[o23]); r23 = newton_terminos(T[o23], F23, 27, [1, 2, 3, 4, 5])
ts23, f223 = spline_texto(T, O, d=6); comprueba_spline(T, O, f223); os23 = spline_eval(T, O, f223, 27)
ej("Chapra 18.28",
r"""
Los datos siguientes dan la concentración de oxígeno disuelto $o$ a nivel del mar en agua dulce en función de la temperatura:
\[
\begin{array}{c|cccccc} T\ (^\circ\mathrm{C}) & 0 & 8 & 16 & 24 & 32 & 40\\ \hline
o\ (\mathrm{mg/L}) & 14.621 & 11.843 & 9.870 & 8.418 & 7.305 & 6.413\end{array}
\]
Estime $o(27)$ con a) interpolación lineal, b) polinomio de interpolación de Newton y c) trazadores cúbicos naturales. El valor exacto es $7.986$ mg/L; calcule el error relativo de cada método.
""", CH + "problema 18.28, p. 409.",
rf"""
a) Entre $24$ y $32$: $o(27)=8.418+\dfrac{{7.305-8.418}}{{8}}(3)={num(ol,4)}$; \ $\varepsilon_t={num(et(ol,7.986),2)}$~\%.

b) Puntos ordenados por cercanía a 27: $24,\ 32,\ 16,\ 40,\ 8,\ 0$.
\[
\begin{{array}}{{ccc}}
n & f_n(27) & \varepsilon_t\ (\%)\\ \hline
""" + r"\\ ".join(f"{n} & {num(v,4)} & {num(et(v,7.986),3)}" for n, v, R in r23) + rf"""
\end{{array}}
\]
A partir del grado 2 el resultado se estabiliza cerca de ${num(r23[2][1],3)}$.

c) Trazador natural (paso constante $h=8$):
""" + ts23 + rf"""
$o(27)=f_4(27)={num(os23,4)}$; \ $\varepsilon_t={num(et(os23,7.986),3)}$~\%.

Newton (desde el grado 2) y el trazador coinciden entre sí (unos $7.966$ a $7.969$ mg/L) y quedan a cerca de 0.2~\% del valor indicado. La interpolación lineal resulta un poco más cercana a $7.986$, pero no porque sea mejor: como la curva es convexa, la cuerda sobrestima, y esa sobrestimación compensa casualmente la diferencia entre la tabla y el valor de referencia (que proviene de otra fuente o fórmula). Con datos tabulados con 4 cifras, los tres métodos son aceptables; los de mayor orden describen mejor la forma de la curva.
""")

# 24. Chapra 18.25
v24 = np.array([0.10377, 0.11144, 0.1254]); s24 = np.array([6.4147, 6.5453, 6.7664])
sl = lin(v24[0], s24[0], v24[1], s24[1], 0.108)
tb24, F24 = tabla_dd(v24, s24, d=6)
sq = F24[0, 0] + F24[0, 1] * (0.108 - v24[0]) + F24[0, 2] * (0.108 - v24[0]) * (0.108 - v24[1])
# c) inversa: f2(v) = 6.6 con la parábola
cq24 = np.polyfit(v24, s24, 2); rr = np.roots(cq24 - np.array([0, 0, 6.6])); vi = [r_.real for r_ in rr if v24[0] <= r_.real <= v24[-1]][0]
vli = lin(s24[1], v24[1], s24[2], v24[2], 6.6)
ej("Chapra 18.25",
r"""
Use la porción de la tabla de vapor para H$_2$O sobrecalentada a 200 MPa:
\[
\begin{array}{c|ccc} v\ (\mathrm{m^3/kg}) & 0.10377 & 0.11144 & 0.1254\\ \hline s\ (\mathrm{kJ/(kg\cdot K)}) & 6.4147 & 6.5453 & 6.7664\end{array}
\]
a) Encuentre la entropía $s$ correspondiente a $v=0.108\ \mathrm{m^3/kg}$ con interpolación lineal. b) Encuentre la misma entropía con interpolación cuadrática. c) Halle el volumen correspondiente a una entropía de $6.6$ con interpolación inversa.
""", CH + "problema 18.25, p. 409.",
rf"""
a) $s(0.108)=6.4147+\dfrac{{6.5453-6.4147}}{{0.11144-0.10377}}(0.108-0.10377)={num(sl,5)}$ kJ/(kg$\cdot$K).

b) Diferencias divididas:
""" + tb24 + rf"""
$f_2(0.108)={num(F24[0,0],4)}+{num(F24[0,1],4)}(0.00423)+({num(F24[0,2],4)})(0.00423)(-0.00344)={num(sq,5)}$. La corrección cuadrática es pequeña (${num(sq-sl,5)}$), así que la tabla es casi lineal en este rango.

c) Se busca $v$ tal que $f_2(v)=6.6$, es decir, la raíz en $[0.11144,\,0.1254]$ de $f_2(v)-6.6=0$ (fórmula cuadrática con la parábola de b): $v\approx\boxed{{{num(vi,5)}\ \mathrm{{m^3/kg}}}}$. (Con interpolación lineal inversa entre los dos últimos puntos se obtendría ${num(vli,5)}$.)
""")

# 25. Chapra 20.44
xb = np.array([1.8, 2, 2.2, 2.4, 2.6]); Jb = np.array([0.5815, 0.5767, 0.556, 0.5202, 0.4708]); tv = 0.568292
o25 = [1, 2, 0, 3, 4]; F25 = difdiv(xb[o25], Jb[o25]); r25 = newton_terminos(xb[o25], F25, 2.1, [1, 2, 3, 4])
ts25, f225 = spline_texto(xb, Jb, d=6); comprueba_spline(xb, Jb, f225); sb = spline_eval(xb, Jb, f225, 2.1)
ej("Chapra 20.44",
r"""
Las funciones de Bessel aparecen en el estudio de campos eléctricos y suelen estar tabuladas:
\[
\begin{array}{c|ccccc} x & 1.8 & 2 & 2.2 & 2.4 & 2.6\\ \hline J_1(x) & 0.5815 & 0.5767 & 0.556 & 0.5202 & 0.4708\end{array}
\]
Estime $J_1(2.1)$ a) con un polinomio de interpolación (Newton, grados 1 a 4) y b) con trazadores cúbicos naturales. El valor verdadero es $0.568292$.
""", CH + "problema 20.44, p. 451.",
r"""a) Puntos ordenados por cercanía a 2.1: $2,\ 2.2,\ 1.8,\ 2.4,\ 2.6$.
\[
\begin{array}{ccc}
n & f_n(2.1) & \varepsilon_t\ (\%)\\ \hline
""" + r"\\ ".join(f"{n} & {num(v,6)} & {num(et(v,tv),4)}" for n, v, R in r25) + rf"""
\end{{array}}
\]
b) Trazador natural ($h=0.2$):
""" + ts25 + rf"""
$J_1(2.1)\approx{num(sb,6)}$; \ $\varepsilon_t={num(et(sb,tv),4)}$~\%.

Los dos métodos dan unas 4 cifras correctas; los datos solo tienen 4 cifras, así que no se puede esperar más exactitud.
""")

# 26. Chapra 20.36
i26 = np.array([0.25, 0.75, 1.25, 1.5, 2.0]); V26 = np.array([-0.45, -0.6, 0.70, 1.88, 6.0])
o26 = [2, 1, 3, 4, 0]; tb26, F26 = tabla_dd(i26[o26], V26[o26], d=4); r26 = newton_terminos(i26[o26], F26, 1.15, [1, 2, 3, 4])
ej("Chapra 20.36",
r"""
Se mide la caída de voltaje $V$ en un resistor para varios valores de la corriente $i$:
\[
\begin{array}{c|ccccc} i & 0.25 & 0.75 & 1.25 & 1.5 & 2.0\\ \hline V & -0.45 & -0.6 & 0.70 & 1.88 & 6.0\end{array}
\]
Use interpolación polinomial de grados 1 a 4 para estimar la caída de voltaje en $i=1.15$. Interprete los resultados.
""", CH + "problema 20.36, p. 450.",
r"Con Newton y los puntos ordenados por cercanía a 1.15 ($1.25,\ 0.75,\ 1.5,\ 2.0,\ 0.25$):" + "\n" + tb26 + r"""
\[
\begin{array}{ccc}
n & V_n(1.15) & \text{término siguiente}\\ \hline
""" + r"\\ ".join(f"{n} & {num(v,4)} & {num(R,4) if not np.isnan(R) else '--'}" for n, v, R in r26) + rf"""
\end{{array}}
\]
La estimación lineal (${num(r26[0][1],3)}$) difiere bastante de las demás; desde el grado 2 los valores quedan entre ${num(r26[1][1],3)}$ y ${num(r26[2][1],3)}$ V y los términos agregados son pequeños. Se adopta $V(1.15)\approx0.34$ V. Si los datos tienen ruido de medición, una regresión (problema 20.37) sería más adecuada que forzar el polinomio por todos los puntos.
""")

# 27. Chapra 20.41
i27 = np.array([-2, -1, -0.5, 0.5, 1, 2]); V27 = np.array([-637, -96.5, -20.5, 20.5, 96.5, 637])
o27 = [3, 2, 4, 1, 5, 0]; tb27, F27 = tabla_dd(i27[o27], V27[o27], d=3); r27 = newton_terminos(i27[o27], F27, 0.10, [1, 2, 3, 4, 5])
ej("Chapra 20.41",
r"""
La ley de Ohm dice que la caída de voltaje en un resistor ideal es $V=iR$, pero los resistores reales no siempre la cumplen. En experimentos muy precisos se midió:
\[
\begin{array}{c|cccccc} i & -2 & -1 & -0.5 & 0.5 & 1 & 2\\ \hline V & -637 & -96.5 & -20.5 & 20.5 & 96.5 & 637\end{array}
\]
Como los datos son suaves y precisos, use interpolación con el polinomio de Newton para calcular $V$ en $i=0.10$. ¿Cuál es el grado del polinomio que generó los datos?
""", CH + "problema 20.41, p. 450.",
r"Puntos ordenados por cercanía a 0.10: $0.5,\ -0.5,\ 1,\ -1,\ 2,\ -2$." + "\n" + tb27 + r"""
\[
\begin{array}{cc}
n & V_n(0.10)\\ \hline
""" + r"\\ ".join(f"{n} & {num(v,4)}" for n, v, R in r27) + r"""
\end{array}
\]
Las diferencias divididas de tercer orden son constantes (74) y las de cuarto y quinto orden son cero: los datos vienen de un polinomio de \textbf{grado 3}, $V=22.5\,i+74\,i^3$ (impar, como debe ser: invertir la corriente invierte el voltaje). Entonces $V(0.10)=22.5(0.1)+74(0.001)=\boxed{2.324\ \text{V}}$, que coincide con $f_3$, $f_4$ y $f_5$.
""")
assert abs(r27[-1][1] - 2.324) < 1e-9

# 28. Burden 3.5 29
t28 = np.array([0, 3, 5, 8, 13.]); d28 = np.array([0, 225, 383, 623, 993.])
ts28, f228 = spline_texto(t28, d28, "sujeto", 75, 72, d=4); comprueba_spline(t28, d28, f228, "sujeto", (75, 72))
p10 = spline_eval(t28, d28, f228, 10); v10 = spline_eval(t28, d28, f228, 10, 1)
tt = np.linspace(0, 13, 130001); vel = np.array([spline_eval(t28, d28, f228, t, 1) for t in tt])
lim = 55 * 5280 / 3600; t1 = tt[np.argmax(vel > lim)]
ej("Burden 3.5 29",
r"""
Se cronometra un automóvil que viaja por una carretera recta en varios puntos. El tiempo está en segundos, la distancia en pies y la velocidad en pies por segundo:
\[
\begin{array}{c|ccccc} \text{Tiempo} & 0 & 3 & 5 & 8 & 13\\ \hline \text{Distancia} & 0 & 225 & 383 & 623 & 993\\ \text{Velocidad} & 75 & 77 & 80 & 74 & 72\end{array}
\]
a) Use un trazador cúbico sujeto (con las velocidades inicial y final como pendientes) para predecir la posición y la velocidad del auto en $t=10$ s.

b) Use la derivada del trazador para determinar si el auto supera alguna vez el límite de 55 mi/h ($=80.67$ pies/s) y, si es así, en qué instante lo supera por primera vez.

c) ¿Cuál es la velocidad máxima predicha?
""", BU + "ejercicio 29 del conjunto 3.5, pp. 162--163.",
ts28 + rf"""

a) $t=10$ está en $[8,13]$: $s(10)={num(p10,1)}$ pies y $s'(10)={num(v10,1)}$ pies/s.

b) Al evaluar $s'(t)$ en todo el intervalo, la velocidad pasa de $80.67$ pies/s por primera vez en $t\approx{num(t1,2)}$ s (en el tramo $[5,8]$).

c) La velocidad máxima predicha es $s'\approx{num(vel.max(),1)}$ pies/s ($\approx{num(vel.max()*3600/5280,1)}$ mi/h) en $t\approx{num(tt[vel.argmax()],2)}$ s: el auto supera el límite por muy poco.
""")

# 29. Chapra 20.6
z29 = np.array([0, 0.5, 1, 1.5, 2, 2.5, 3.]); T29 = np.array([70, 68, 55, 22, 13, 11, 10.])
ts29, f229 = spline_texto(z29, T29, d=4); comprueba_spline(z29, T29, f229)
k_ = int(np.where(np.sign(f229[1:-1])[:-1] != np.sign(f229[1:-1])[1:])[0][0]) + 1   # f'' cambia de signo entre z_k y z_k+1
zi = z29[k_] - f229[k_] * (z29[k_ + 1] - z29[k_]) / (f229[k_ + 1] - f229[k_])        # f'' es lineal en cada tramo
dTdz = spline_eval(z29, T29, f229, zi, 1)
J = -0.02 * dTdz / 100      # dT/dz en °C/m -> °C/cm
ej("Chapra 20.6",
r"""
Un tanque está estratificado térmicamente:
\[
\begin{array}{c|ccccccc} \text{Profundidad } z\ (\mathrm{m}) & 0 & 0.5 & 1.0 & 1.5 & 2.0 & 2.5 & 3.0\\ \hline T\ (^\circ\mathrm{C}) & 70 & 68 & 55 & 22 & 13 & 11 & 10\end{array}
\]
El tanque se idealiza como dos zonas separadas por un gradiente fuerte de temperatura, la termoclina, cuya profundidad es el punto de inflexión de la curva temperatura-profundidad ($d^2T/dz^2=0$). Allí el flujo de calor se calcula con la ley de Fourier, $J=-k\,\dfrac{dT}{dz}$. Use un trazador cúbico natural para determinar la profundidad de la termoclina y, con $k=0.02$ cal/(s$\cdot$cm$\cdot^\circ$C), calcule el flujo a través de esa interfaz.
""", CH + "problema 20.6, p. 445.",
ts29 + rf"""

En cada tramo $f''$ es lineal, así que la inflexión está donde $f''$ cambia de signo: entre $z={num(z29[k_])}$ ($f''={num(f229[k_],3)}$) y $z={num(z29[k_+1])}$ ($f''={num(f229[k_+1],3)}$). Interpolando linealmente:
\[
z_{{\text{{termo}}}}={num(z29[k_])}-\frac{{{num(f229[k_],3)}(0.5)}}{{{num(f229[k_+1],3)}-({num(f229[k_],3)})}}=\boxed{{{num(zi,3)}\ \mathrm{{m}}}}
\]
Derivando el trazador en ese punto: $\dfrac{{dT}}{{dz}}={num(dTdz,2)}\ ^\circ\mathrm{{C/m}}={num(dTdz/100,4)}\ ^\circ\mathrm{{C/cm}}$.
\[
J=-0.02({num(dTdz/100,4)})=\boxed{{{num(J,5)}\ \mathrm{{cal/(s\cdot cm^2)}}}}
\]
El flujo es positivo: el calor va hacia abajo, de la capa caliente a la fría. Ojo con las unidades: $k$ está en cm, así que el gradiente debe pasarse a °C/cm.
""")

# ------------------------------------------------------------------ SALIDA
if __name__ == "__main__":
    escribir(EJ, BANCO, "interp", "Interpolación polinomial y trazadores (splines)",
             {"basico": [1, 2, 3, 4, 5, 6], "intermedio": [7, 8, 9, 10, 11, 12],
              "avanzado": [13, 14, 15, 16, 17], "codigo": [18, 19, 20, 21, 22],
              "aplicacion": [23, 24, 25, 26, 27, 28, 29]}, "gen_interpolacion.py")
    print(len(EJ), "ejercicios")
