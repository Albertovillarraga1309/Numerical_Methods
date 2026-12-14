"""Genera bancos/U5-derivacion (ejercicios.tex y niveles.tex) y ejecuta los programas de codigo/.
Ejecutar: python3 verificacion/U5/gen_derivacion.py
Todas las cifras de las soluciones se calculan aquí con NumPy (y se comparan con derivadas analíticas,
numpy.gradient o scipy cuando corresponde)."""
import math
import numpy as np
from scipy.integrate import quad
from lib5 import *

BANCO = "U5-derivacion"
CARPETA = f"{RAIZ}/bancos/{BANCO}/codigo"
EJ = []
def ej(com, enun, fuente, sol):
    EJ.append((com, enun.strip(), fuente, sol.strip()))
def codigo(f):
    return r"\VerbatimInput[fontsize=\small,frame=single]{\RaizBanco bancos/" + BANCO + "/codigo/" + f + "}"
def salida(f):
    return r"\VerbatimInput[fontsize=\small,frame=lines,label=Salida]{\RaizBanco bancos/" + BANCO + "/codigo/" + f.replace(".py", "-salida.txt") + "}"
def tabla_d(filas, vt, d=6, enc="f'(x)"):
    return (r"\[\begin{array}{lrr}\text{Fórmula} & " + enc + r" & \varepsilon_t\ (\%)\\ \hline "
            + r"\\ ".join(rf"\text{{{m}}} & {num(v,d)} & {num(et(v,vt),3)}" for m, v in filas) + r"\end{array}\]")
def seis(f, x, h):
    return [("Adelante, $O(h)$", adelante1(f, x, h)), ("Atrás, $O(h)$", atras1(f, x, h)),
            ("Adelante, $O(h^2)$", adelante2(f, x, h)), ("Atrás, $O(h^2)$", atras2(f, x, h)),
            ("Centrada, $O(h^2)$", centrada2(f, x, h)), ("Centrada, $O(h^4)$", centrada4(f, x, h))]

FORM1 = r"""\[
\begin{aligned}
&\text{Adelante } O(h):\ \frac{f_{i+1}-f_i}{h} &&\text{Atrás } O(h):\ \frac{f_i-f_{i-1}}{h}\\
&\text{Adelante } O(h^2):\ \frac{-f_{i+2}+4f_{i+1}-3f_i}{2h} &&\text{Atrás } O(h^2):\ \frac{3f_i-4f_{i-1}+f_{i-2}}{2h}\\
&\text{Centrada } O(h^2):\ \frac{f_{i+1}-f_{i-1}}{2h} &&\text{Centrada } O(h^4):\ \frac{-f_{i+2}+8f_{i+1}-8f_{i-1}+f_{i-2}}{12h}
\end{aligned}
\]"""
EC239 = r"""\[
f'(x)\approx f(x_0)\frac{2x-x_1-x_2}{(x_0-x_1)(x_0-x_2)}+f(x_1)\frac{2x-x_0-x_2}{(x_1-x_0)(x_1-x_2)}+f(x_2)\frac{2x-x_0-x_1}{(x_2-x_0)(x_2-x_1)}
\]"""
def vals(f, x, h, ks):
    return ", ".join(rf"$f({num(x+k*h,6)})={num(f(x+k*h),6)}$" for k in ks)

# ================================================================== BÁSICO
# 1. Chapra 23.1
f1 = np.sin; x1 = np.pi / 4; h1 = np.pi / 12; r1 = seis(f1, x1, h1); vt1 = np.cos(x1)
ej("Chapra 23.1",
r"""
Calcule las aproximaciones por diferencias hacia adelante y hacia atrás de $O(h)$ y $O(h^2)$, y por diferencias centradas de $O(h^2)$ y $O(h^4)$, de la primera derivada de $y=\sin x$ en $x=\pi/4$, con $h=\pi/12$. Estime el error relativo porcentual verdadero de cada aproximación.
""", CH + "problema 23.1, p. 524.",
"Fórmulas:\n" + FORM1 + rf"""
Valores ($x$ en radianes): {vals(f1, x1, h1, range(-2, 3))}. Valor verdadero: $\cos(\pi/4)={num(vt1,6)}$.
""" + tabla_d(r1, vt1) + r"""
Las fórmulas de $O(h)$ tienen errores del orden de 10~\%; las de $O(h^2)$, de 1 a 3~\% (la centrada es la mejor de las tres), y la centrada de $O(h^4)$ casi no tiene error. Las fórmulas hacia adelante y hacia atrás de $O(h^2)$ usan tres puntos y aun así son peores que la centrada, porque toman datos de un solo lado.
""")

# 2. Burden 4.1 1 y 3
xa = np.array([.5, .6, .7]); ya = np.array([.4794, .5646, .6442]); xb = np.array([0, .2, .4]); yb = np.array([0, .7414, 1.3718])
fb = lambda x: np.exp(x) - 2 * x ** 2 + 3 * x - 1; dfb = lambda x: np.exp(x) - 4 * x + 3
assert np.allclose(np.sin(xa), ya, atol=5e-5) and np.allclose(fb(xb), yb, atol=5e-5)
def ab(x, y):
    h = x[1] - x[0]; d = np.empty(3); d[:2] = (y[1:] - y[:2]) / h; d[2] = (y[2] - y[1]) / h; return d
da, db = ab(xa, ya), ab(xb, yb)
ej("Burden 4.1 1 y 3",
r"""
Use las fórmulas de diferencias hacia adelante y hacia atrás de $O(h)$ para completar la columna $f'(x)$ de cada tabla (use adelante donde sea posible y atrás en el último punto):
\[
\text{a) }\begin{array}{c|c|c} x & f(x) & f'(x)\\ \hline 0.5 & 0.4794 & \\ 0.6 & 0.5646 & \\ 0.7 & 0.6442 & \end{array}
\qquad\qquad
\text{b) }\begin{array}{c|c|c} x & f(x) & f'(x)\\ \hline 0.0 & 0.00000 & \\ 0.2 & 0.74140 & \\ 0.4 & 1.3718 & \end{array}
\]
Los datos se tomaron de a) $f(x)=\sin x$ y b) $f(x)=e^x-2x^2+3x-1$. Calcule el error real de cada aproximación.
""", BU + "ejercicios 1 y 3 del conjunto 4.1, p. 182.",
rf"""
a) $h=0.1$. $f'(0.5)\approx\dfrac{{0.5646-0.4794}}{{0.1}}={num(da[0],4)}$; \ $f'(0.6)\approx\dfrac{{0.6442-0.5646}}{{0.1}}={num(da[1],4)}$; \ $f'(0.7)\approx$ (atrás) ${num(da[2],4)}$.
\[
\begin{{array}}{{cccc}} x & \text{{aprox.}} & f'(x)=\cos x & \text{{error}}\\ \hline
""" + r"\\ ".join(f"{num(x,1)} & {num(d,4)} & {num(np.cos(x),4)} & {num(abs(np.cos(x)-d),4)}" for x, d in zip(xa, da)) + rf"""
\end{{array}}
\]
b) $h=0.2$. $f'(0)\approx\dfrac{{0.7414-0}}{{0.2}}={num(db[0],4)}$; \ $f'(0.2)\approx\dfrac{{1.3718-0.7414}}{{0.2}}={num(db[1],4)}$; \ $f'(0.4)\approx{num(db[2],4)}$.
\[
\begin{{array}}{{cccc}} x & \text{{aprox.}} & f'(x)=e^x-4x+3 & \text{{error}}\\ \hline
""" + r"\\ ".join(f"{num(x,1)} & {num(d,4)} & {num(dfb(x),4)} & {num(abs(dfb(x)-d),4)}" for x, d in zip(xb, db)) + r"""
\end{array}
\]
Los errores son del orden de $h\,|f''|/2$, como corresponde a fórmulas de $O(h)$; en b) el paso es el doble y la curvatura es mayor, así que los errores son más grandes.
""")

# 3. Chapra 23.3
f3 = np.exp; x3 = 2.; h3 = .1; vt3 = np.exp(2)
c2, c4 = centrada2(f3, x3, h3), centrada4(f3, x3, h3); s2, s4 = seg_centrada2(f3, x3, h3), seg_centrada4(f3, x3, h3)
ej("Chapra 23.3",
r"""
Use aproximaciones por diferencias centradas para estimar la primera y la segunda derivadas de $y=e^x$ en $x=2$ con $h=0.1$. Emplee las fórmulas de $O(h^2)$ y de $O(h^4)$ y calcule el error relativo porcentual de cada estimación.
""", CH + "problema 23.3, p. 524.",
rf"""
Valores: {vals(f3, x3, h3, range(-2, 3))}. Valor verdadero de las dos derivadas: $e^2={num(vt3,6)}$.
\[
\begin{{aligned}}
f'&\approx\frac{{f_{{i+1}}-f_{{i-1}}}}{{2h}}={num(c2,6)}\ ({num(et(c2,vt3),4)}~\%)\\
f'&\approx\frac{{-f_{{i+2}}+8f_{{i+1}}-8f_{{i-1}}+f_{{i-2}}}}{{12h}}={num(c4,6)}\ ({sig(et(c4,vt3),2)}~\%)\\
f''&\approx\frac{{f_{{i+1}}-2f_i+f_{{i-1}}}}{{h^2}}={num(s2,6)}\ ({num(et(s2,vt3),4)}~\%)\\
f''&\approx\frac{{-f_{{i+2}}+16f_{{i+1}}-30f_i+16f_{{i-1}}-f_{{i-2}}}}{{12h^2}}={num(s4,6)}\ ({sig(et(s4,vt3),2)}~\%)
\end{{aligned}}
\]
Las fórmulas de $O(h^4)$ reducen el error unas mil veces. Para $f''$ el redondeo empieza a pesar: se divide entre $h^2=0.01$, así que conviene trabajar con todas las cifras de la calculadora.
""")

# 4. Burden 4.1 5a y 7a
x4 = np.array([1.1, 1.2, 1.3, 1.4]); y4 = np.array([9.025013, 11.02318, 13.46374, 16.44465])
assert np.allclose(np.exp(2 * x4), y4, atol=1e-5)
d4 = np.array([(-3 * y4[0] + 4 * y4[1] - y4[2]) / .2, (y4[2] - y4[0]) / .2, (y4[3] - y4[1]) / .2, (3 * y4[3] - 4 * y4[2] + y4[1]) / .2])
v4 = 2 * np.exp(2 * x4)
ej("Burden 4.1 5a y 7a",
r"""
Use la fórmula de tres puntos más exacta en cada caso (centrada en los puntos interiores; hacia adelante o hacia atrás de $O(h^2)$ en los extremos) para completar la tabla. Los datos provienen de $f(x)=e^{2x}$: calcule también el error real de cada aproximación.
\[
\begin{array}{c|c|c} x & f(x) & f'(x)\\ \hline 1.1 & 9.025013 & \\ 1.2 & 11.02318 & \\ 1.3 & 13.46374 & \\ 1.4 & 16.44465 & \end{array}
\]
""", BU + "ejercicios 5a y 7a del conjunto 4.1, pp. 182--183.",
rf"""
$h=0.1$.
\[
\begin{{aligned}}
f'(1.1)&\approx\frac{{-3(9.025013)+4(11.02318)-13.46374}}{{0.2}}={num(d4[0],5)}\\
f'(1.2)&\approx\frac{{13.46374-9.025013}}{{0.2}}={num(d4[1],5)}\\
f'(1.3)&\approx\frac{{16.44465-11.02318}}{{0.2}}={num(d4[2],5)}\\
f'(1.4)&\approx\frac{{3(16.44465)-4(13.46374)+11.02318}}{{0.2}}={num(d4[3],5)}
\end{{aligned}}
\]
\[
\begin{{array}}{{cccc}} x & \text{{aprox.}} & 2e^{{2x}} & \text{{error}}\\ \hline
""" + r"\\ ".join(f"{num(x,1)} & {num(d,5)} & {num(v,5)} & {num(abs(v-d),5)}" for x, d, v in zip(x4, d4, v4)) + r"""
\end{array}
\]
Los errores de los extremos son aproximadamente el doble de los de los puntos interiores: las fórmulas de un solo lado tienen un coeficiente de error mayor ($h^2f'''/3$ frente a $h^2f'''/6$).
""")

# 5. Chapra 23.8 a b e
casos5 = [("a", r"y=x^3+4x-15", lambda x: x ** 3 + 4 * x - 15, lambda x: 3 * x ** 2 + 4, 0., .25, r"3x^2+4"),
          ("b", r"y=x^2\cos x", lambda x: x ** 2 * np.cos(x), lambda x: 2 * x * np.cos(x) - x ** 2 * np.sin(x), .4, .1, r"2x\cos x-x^2\sin x"),
          ("c", r"y=e^x+x", lambda x: np.exp(x) + x, lambda x: np.exp(x) + 1, 2., .2, r"e^x+1")]
ej("Chapra 23.8 a b e",
r"""
Calcule la aproximación por diferencias centradas de $O(h^4)$ de la primera derivada de cada función en el punto y con el paso que se indican, y compare con la derivada analítica:

a) $y=x^3+4x-15$ en $x=0$, $h=0.25$. \quad b) $y=x^2\cos x$ en $x=0.4$, $h=0.1$. \quad c) $y=e^x+x$ en $x=2$, $h=0.2$.
""", CH + "problema 23.8, incisos a), b) y e), p. 524.",
r"Fórmula: $f'(x_i)\approx\dfrac{-f(x_{i+2})+8f(x_{i+1})-8f(x_{i-1})+f(x_{i-2})}{12h}$." + "\n\n" + "\n\n".join(
    rf"""{l}) {vals(f, x, h, (-2, -1, 1, 2))}. Aproximación: ${num(centrada4(f, x, h), 7)}$; analítica $y'={der}={num(df(x), 7)}$; error ${sig(abs(df(x) - centrada4(f, x, h)), 2)}$."""
    for l, n, f, df, x, h, der in casos5) + r"""

En a) el resultado es exacto: el error de la fórmula es proporcional a $f^{(5)}$, que es cero para un polinomio cúbico. En b) y c) el error es muy pequeño.
""")
assert abs(centrada4(casos5[0][2], 0, .25) - 4) < 1e-12

# ================================================================== INTERMEDIO
# 6. Chapra 23.2
f6 = np.log10; r6 = seis(f6, 25., 2.); vt6 = 1 / (25 * np.log(10))
ej("Chapra 23.2",
r"""
Repita el cálculo de las seis aproximaciones de la primera derivada (adelante y atrás de $O(h)$ y $O(h^2)$; centradas de $O(h^2)$ y $O(h^4)$) para $y=\log_{10}x$ en $x=25$ con $h=2$. Estime el error relativo porcentual verdadero de cada una.
""", CH + "problema 23.2, p. 524 (en el libro, $y=\\log x$; aquí se toma base 10).",
rf"""
Valores: {vals(f6, 25., 2., range(-2, 3))}. Valor verdadero: $\dfrac{{1}}{{x\ln10}}=\dfrac{{1}}{{25\ln10}}={num(vt6,7)}$.
""" + tabla_d(r6, vt6, d=7) + r"""
Como la función es casi lineal en $[21,29]$, todas las aproximaciones son buenas; aun así se ve el orden de cada fórmula: las de $O(h)$ tienen errores de algunos porcentajes, las de $O(h^2)$ de décimas o centésimas y la centrada de $O(h^4)$ es casi exacta. Si se usara $\ln x$, todas las derivadas y valores se multiplicarían por $\ln10$ y los errores relativos serían los mismos.
""")

# 7. Chapra 23.6
f7 = lambda x: 2 * x ** 4 - 6 * x ** 3 - 12 * x - 8
p7 = lagrange_deriv(-.5, 1, 2, f7(-.5), f7(1), f7(2), 0); c7 = centrada2(f7, 0, 1)
ej("Chapra 23.6",
r"""
La ecuación siguiente da la derivada de la parábola que pasa por tres puntos $(x_0,f_0)$, $(x_1,f_1)$, $(x_2,f_2)$, que no necesitan estar igualmente espaciados:
""" + EC239 + r"""
Úsela para estimar la primera derivada de $y=2x^4-6x^3-12x-8$ en $x=0$, con los puntos $x_0=-0.5$, $x_1=1$ y $x_2=2$. Compare el resultado con el valor verdadero y con la diferencia centrada de $O(h^2)$ con $h=1$.
""", CH + "problema 23.6, p. 524 (ecuación 23.9, p. 520).",
rf"""
$f(-0.5)={num(f7(-.5),4)}$, $f(1)={num(f7(1))}$, $f(2)={num(f7(2))}$. En $x=0$:
\[
f'(0)\approx{num(f7(-.5),4)}\frac{{0-1-2}}{{(-1.5)(-2.5)}}+({num(f7(1))})\frac{{0+0.5-2}}{{(1.5)(-1)}}+({num(f7(2))})\frac{{0+0.5-1}}{{(2.5)(1)}}={num(p7,4)}
\]
Valor verdadero: $y'=8x^3-18x^2-12\Rightarrow y'(0)=-12$. Error: ${num(et(p7,-12),2)}$~\%.

Centrada con $h=1$: $f(1)={num(f7(1))}$, $f(-1)={num(f7(-1))}$; $\dfrac{{{num(f7(1))}-{num(f7(-1))}}}{{2}}={num(c7)}$, error ${num(et(c7,-12),2)}$~\%.

Las dos estimaciones son malas porque los pasos son grandes y la función tiene términos de grado 3 y 4. Para la centrada el error se puede predecir exactamente: como $f$ es de grado 4, $\dfrac{{f(h)-f(-h)}}{{2h}}=f'(0)+\dfrac{{h^2}}{{6}}f'''(0)$ (los términos pares se cancelan y $f^{{(5)}}=0$); con $f'''(0)=-36$ y $h=1$: $-12-6=-18$, exactamente lo que dio. La fórmula de tres puntos desiguales usa información de los dos lados de $x=0$ y queda más cerca.
""")
assert abs(c7 - (-18)) < 1e-12 and abs(p7 + 13.5) < 1e-12

# 8. Burden 4.1 21
x8 = np.array([.2, .4, .6, .8, 1.]); y8 = np.array([.9798652, .9177710, .8080348, .6386093, .3843735])
d8a = (-25 * y8[0] + 48 * y8[1] - 36 * y8[2] + 16 * y8[3] - 3 * y8[4]) / (12 * .2)
d8b = (-25 * y8[4] + 48 * y8[3] - 36 * y8[2] + 16 * y8[1] - 3 * y8[0]) / (12 * -.2)
d8c = (y8[0] - 8 * y8[1] + 8 * y8[3] - y8[4]) / (12 * .2)
ej("Burden 4.1 21",
r"""
Considere la tabla de datos
""" + datos(x8, y8, d=7) + r"""
Las fórmulas de cinco puntos son
\[
\begin{aligned}
&\text{En el extremo:}\quad f'(x_0)\approx\frac{1}{12h}\big[-25f(x_0)+48f(x_0+h)-36f(x_0+2h)\\
&\hspace{5cm}+16f(x_0+3h)-3f(x_0+4h)\big]\\
&\text{Centrada:}\quad f'(x_0)\approx\frac{1}{12h}\big[f(x_0-2h)-8f(x_0-h)+8f(x_0+h)-f(x_0+2h)\big]
\end{aligned}
\]
(la fórmula del extremo se usa con $h>0$ en el extremo izquierdo y con $h<0$ en el derecho). Aproxime a) $f'(0.2)$, b) $f'(1.0)$ y c) $f'(0.6)$.
""", BU + "ejercicio 21 del conjunto 4.1, p. 184 (ecuaciones 4.6 y 4.7, p. 177).",
rf"""
a) Extremo, $x_0=0.2$, $h=0.2$:
\[
\begin{{aligned}}f'(0.2)&\approx\tfrac{{1}}{{2.4}}\big[-25(0.9798652)+48(0.9177710)-36(0.8080348)\\&\qquad+16(0.6386093)-3(0.3843735)\big]={num(d8a,6)}\end{{aligned}}
\]
b) Extremo, $x_0=1.0$, $h=-0.2$ (los puntos son $1.0,\ 0.8,\ 0.6,\ 0.4,\ 0.2$):
\[
\begin{{aligned}}f'(1.0)&\approx\tfrac{{1}}{{-2.4}}\big[-25(0.3843735)+48(0.6386093)-36(0.8080348)\\&\qquad+16(0.9177710)-3(0.9798652)\big]={num(d8b,6)}\end{{aligned}}
\]
c) Centrada, $x_0=0.6$, $h=0.2$:
\[
f'(0.6)\approx\frac{{0.9798652-8(0.9177710)+8(0.6386093)-0.3843735}}{{2.4}}={num(d8c,6)}
\]
La función decrece cada vez más rápido, de modo que $f'$ es negativa y crece en magnitud al aumentar $x$. Con $h=0.2$ las fórmulas de cinco puntos ($O(h^4)$) son mucho más confiables que las de tres puntos.
""")

# 9. Chapra 23.21
t9 = np.arange(0, 17, 2.); x9 = np.array([0, .7, 1.8, 3.4, 5.1, 6.3, 7.3, 8.0, 8.4])
fi = lambda t: x9[int(t / 2)]
v9 = [centrada2(fi, 10, 2), adelante2(fi, 10, 2), atras2(fi, 10, 2)]
a9 = [seg_centrada2(fi, 10, 2), seg_adelante2(fi, 10, 2), seg_atras2(fi, 10, 2)]
ej("Chapra 23.21",
r"""
Use los datos siguientes para encontrar la velocidad y la aceleración en $t=10$ s:
""" + datos(t9, x9, r"t\ (\mathrm{s})", r"x\ (\mathrm{m})") + r"""
Emplee fórmulas de diferencias finitas de segundo orden, $O(h^2)$: a) centradas, b) hacia adelante y c) hacia atrás.
""", CH + "problema 23.21, p. 525.",
r"""
$h=2$ s. Fórmulas de $O(h^2)$ para la segunda derivada: centrada $\dfrac{f_{i+1}-2f_i+f_{i-1}}{h^2}$; adelante $\dfrac{-f_{i+3}+4f_{i+2}-5f_{i+1}+2f_i}{h^2}$; atrás $\dfrac{2f_i-5f_{i-1}+4f_{i-2}-f_{i-3}}{h^2}$.
\[
\begin{array}{lcc}
\text{Fórmula} & v=dx/dt\ (\mathrm{m/s}) & a=d^2x/dt^2\ (\mathrm{m/s^2})\\ \hline
""" + rf"""\text{{a) Centrada}} & \dfrac{{7.3-5.1}}{{4}}={num(v9[0],4)} & \dfrac{{7.3-2(6.3)+5.1}}{{4}}={num(a9[0],4)}\\
\text{{b) Adelante}} & \dfrac{{-8.0+4(7.3)-3(6.3)}}{{4}}={num(v9[1],4)} & \dfrac{{-8.4+4(8.0)-5(7.3)+2(6.3)}}{{4}}={num(a9[1],4)}\\
\text{{c) Atrás}} & \dfrac{{3(6.3)-4(5.1)+3.4}}{{4}}={num(v9[2],4)} & \dfrac{{2(6.3)-5(5.1)+4(3.4)-1.8}}{{4}}={num(a9[2],4)}
\end{{array}}
\]
Las velocidades coinciden razonablemente (unos 0.55 m/s). Las aceleraciones son negativas (el móvil frena), pero difieren mucho entre sí: la segunda derivada amplifica las irregularidades de los datos medidos. La centrada es la más confiable.
""")

# 10. Chapra 23.16
f10 = lambda x, y: 3 * x * y + 3 * x - x ** 3 - 3 * y ** 3; D = 1e-4
fx10 = (f10(1 + D, 1) - f10(1 - D, 1)) / (2 * D); fy10 = (f10(1, 1 + D) - f10(1, 1 - D)) / (2 * D)
fxy10 = (f10(1 + D, 1 + D) - f10(1 + D, 1 - D) - f10(1 - D, 1 + D) + f10(1 - D, 1 - D)) / (4 * D * D)
ej("Chapra 23.16",
r"""
Evalúe $\dfrac{\partial f}{\partial x}$, $\dfrac{\partial f}{\partial y}$ y $\dfrac{\partial^2 f}{\partial x\,\partial y}$ para la función
\[
f(x,y)=3xy+3x-x^3-3y^3
\]
en $x=y=1$, a) analíticamente y b) numéricamente con diferencias centradas, $\Delta x=\Delta y=0.0001$. Para la derivada mixta use
\[
\frac{\partial^2f}{\partial x\,\partial y}\approx\frac{f(x+\Delta x,y+\Delta y)-f(x+\Delta x,y-\Delta y)-f(x-\Delta x,y+\Delta y)+f(x-\Delta x,y-\Delta y)}{4\,\Delta x\,\Delta y}.
\]
""", CH + "problema 23.16, p. 524.",
rf"""
a) $f_x=3y+3-3x^2=3$; \ $f_y=3x-9y^2=-6$; \ $f_{{xy}}=3$.

b) Se deja fija una variable y se deriva respecto a la otra:
\[
\frac{{\partial f}}{{\partial x}}\approx\frac{{f(1.0001,1)-f(0.9999,1)}}{{0.0002}}={num(fx10,6)},\qquad
\frac{{\partial f}}{{\partial y}}\approx\frac{{f(1,1.0001)-f(1,0.9999)}}{{0.0002}}={num(fy10,6)}
\]
\[
\frac{{\partial^2 f}}{{\partial x\,\partial y}}\approx\frac{{f(1.0001,1.0001)-f(1.0001,0.9999)-f(0.9999,1.0001)+f(0.9999,0.9999)}}{{4(0.0001)^2}}={num(fxy10,4)}
\]
Las primeras derivadas coinciden con 8 cifras (el error de truncamiento es del orden de $\Delta x^2=10^{{-8}}$). En la derivada mixta se divide entre $4\times10^{{-8}}$, así que el redondeo de la calculadora puede afectar las últimas cifras: hay que conservar todas las cifras de los valores de $f$.
""")
assert abs(fx10 - 3) < 1e-6 and abs(fy10 + 6) < 1e-6 and abs(fxy10 - 3) < 1e-3

# ================================================================== AVANZADO
# 11. Burden 4.1 13 y 14
y11 = np.array([2.4142, 2.6734, 2.8974, 3.0976, 3.2804])
d11 = (y11[0] - 8 * y11[1] + 8 * y11[3] - y11[4]) / 12; d11c = (y11[3] - y11[1]) / 2
ej("Burden 4.1 13 y 14",
r"""
Use los datos siguientes y el hecho de que las primeras cinco derivadas de $f$ en $[1,5]$ están acotadas por 2, 3, 6, 12 y 23, respectivamente, para aproximar $f'(3)$ con la mayor exactitud posible. Encuentre una cota del error.
""" + datos(np.arange(1, 6.), y11) + r"""
¿Qué cambia si solo se sabe que la tercera derivada está acotada por 4? Recuerde los términos de error: centrada de tres puntos $-\dfrac{h^2}{6}f'''(\xi)$ y centrada de cinco puntos $\dfrac{h^4}{30}f^{(5)}(\xi)$.
""", BU + "ejercicios 13 y 14 del conjunto 4.1, p. 183.",
rf"""
Con $h=1$ la fórmula más exacta es la centrada de cinco puntos:
\[
f'(3)\approx\frac{{f(1)-8f(2)+8f(4)-f(5)}}{{12}}=\frac{{2.4142-8(2.6734)+8(3.0976)-3.2804}}{{12}}=\boxed{{{num(d11,5)}}}
\]
Cota: $|E|\le\dfrac{{h^4}}{{30}}\max|f^{{(5)}}|=\dfrac{{23}}{{30}}\approx0.77$. Es una cota grande porque $h=1$ no es pequeño.

Con la centrada de tres puntos: $f'(3)\approx\dfrac{{3.0976-2.6734}}{{2}}={num(d11c,4)}$, con cota $\dfrac{{h^2}}{{6}}\max|f'''|=\dfrac{{6}}{{6}}=1$.

Si solo se sabe que $|f'''|\le4$, no hay información sobre $f^{{(5)}}$ y la fórmula de cinco puntos no tiene cota. Entonces se usa la de tres puntos, $f'(3)\approx{num(d11c,4)}$, con cota $\dfrac{{4}}{{6}}\approx0.67$. Moraleja: la fórmula de mayor orden solo es «más exacta» si las derivadas altas no son grandes.
""")

# 12. Chapra 23.20 (tercera derivada)
A12 = np.array([[1, 1, 1, 1], [-2, -1, 1, 2], [4, 1, 1, 4], [-8, -1, 1, 8.]]); c12 = np.linalg.solve(A12, [0, 0, 0, 6])
assert np.allclose(c12, [-.5, 1, -1, .5])
g12 = lambda x: np.sin(x); h12 = .1
d3 = (g12(1 + 2 * h12) - 2 * g12(1 + h12) + 2 * g12(1 - h12) - g12(1 - 2 * h12)) / (2 * h12 ** 3)
ej("Chapra 23.20",
r"""
Use expansiones en serie de Taylor para obtener una aproximación de la tercera derivada por diferencias finitas centradas con exactitud de segundo orden. Use las cuatro expansiones de $f(x_{i-2})$, $f(x_{i-1})$, $f(x_{i+1})$ y $f(x_{i+2})$ alrededor de $x_i$ (con pasos $h$ y $2h$), combínelas para eliminar la primera y la segunda derivadas, y conserve suficientes términos para identificar el primer término truncado. Pruebe la fórmula con $f(x)=\sin x$ en $x=1$ y $h=0.1$.
""", CH + "problema 23.20, p. 525.",
r"""
Expansiones (con $f_i^{(k)}$ en $x_i$):
\[
f_{i\pm1}=f_i\pm hf_i'+\frac{h^2}{2}f_i''\pm\frac{h^3}{6}f_i'''+\frac{h^4}{24}f_i^{(4)}\pm\frac{h^5}{120}f_i^{(5)}+\cdots
\]
\[
f_{i\pm2}=f_i\pm2hf_i'+2h^2f_i''\pm\frac{4h^3}{3}f_i'''+\frac{2h^4}{3}f_i^{(4)}\pm\frac{4h^5}{15}f_i^{(5)}+\cdots
\]
Las diferencias eliminan los términos pares ($f_i$, $f''$, $f^{(4)}$):
\[
f_{i+1}-f_{i-1}=2hf'+\frac{h^3}{3}f'''+\frac{h^5}{60}f^{(5)},\qquad f_{i+2}-f_{i-2}=4hf'+\frac{8h^3}{3}f'''+\frac{8h^5}{15}f^{(5)}
\]
Para eliminar $f'$ se resta el doble de la primera a la segunda:
\[
f_{i+2}-2f_{i+1}+2f_{i-1}-f_{i-2}=2h^3f'''+\Big(\frac{8}{15}-\frac{1}{30}\Big)h^5f^{(5)}=2h^3f'''+\frac{h^5}{2}f^{(5)}
\]
\[
\boxed{f'''(x_i)=\frac{f_{i+2}-2f_{i+1}+2f_{i-1}-f_{i-2}}{2h^3}-\frac{h^2}{4}f^{(5)}(\xi)}
\]
El primer término truncado es proporcional a $h^2$: la fórmula es de segundo orden.

Prueba: $\dfrac{\sin1.2-2\sin1.1+2\sin0.9-\sin0.8}{2(0.1)^3}=""" + num(d3, 6) + r"""$; el valor exacto es $-\cos1=""" + num(-np.cos(1), 6) + r"""$ y el error ($""" + num(abs(d3 + np.cos(1)), 5) + r"""$) es parecido a la estimación $\frac{h^2}{4}|f^{(5)}|=\frac{0.01}{4}\cos1\approx""" + num(.01 / 4 * np.cos(1), 5) + r"""$.
""")

# 13. Burden 4.1 22 y 23
A13 = np.array([[1, 1, 1, 1, 1], [-1, 0, 1, 2, 3], [1, 0, 1, 4, 9], [-1, 0, 1, 8, 27], [1, 0, 1, 16, 81.]])
w13 = np.linalg.solve(A13, [0, 1, 0, 0, 0]) * 12
assert np.allclose(w13, [-3, -10, 18, -6, 1])
q04 = (-3 * y8[0] - 10 * y8[1] + 18 * y8[2] - 6 * y8[3] + y8[4]) / (12 * .2)
q08 = (-3 * y8[4] - 10 * y8[3] + 18 * y8[2] - 6 * y8[1] + y8[0]) / (12 * -.2)
ej("Burden 4.1 22 y 23",
r"""
a) Deduzca una fórmula de cinco puntos de $O(h^4)$ para aproximar $f'(x_0)$ que use $f(x_0-h)$, $f(x_0)$, $f(x_0+h)$, $f(x_0+2h)$ y $f(x_0+3h)$. Sugerencia: escriba $f'(x_0)\approx\frac{1}{12h}\big[Af(x_0-h)+Bf(x_0)+Cf(x_0+h)+Df(x_0+2h)+Ef(x_0+3h)\big]$, desarrolle cada término en serie de Taylor y exija que la fórmula sea exacta para $1,\ x,\ x^2,\ x^3,\ x^4$.

b) Use la fórmula con los datos siguientes para aproximar $f'(0.4)$ y $f'(0.8)$:
""" + datos(x8, y8, d=7) + "\n",
BU + "ejercicios 22 y 23 del conjunto 4.1, p. 184 (datos del ejercicio 21).",
rf"""
a) Con $x_0=0$ y $h=1$ (el resultado se reescala después), los nodos son $-1,0,1,2,3$ y la fórmula $\frac{{1}}{{12}}\sum w_kf(k)$ debe dar la derivada exacta en $0$ de $1,x,x^2,x^3,x^4$ (que es $0,1,0,0,0$):
\[
\begin{{bmatrix}}1&1&1&1&1\\-1&0&1&2&3\\1&0&1&4&9\\-1&0&1&8&27\\1&0&1&16&81\end{{bmatrix}}\begin{{bmatrix}}A\\B\\C\\D\\E\end{{bmatrix}}=\begin{{bmatrix}}0\\12\\0\\0\\0\end{{bmatrix}}
\ \Rightarrow\ A=-3,\ B=-10,\ C=18,\ D=-6,\ E=1.
\]
\[
\boxed{{f'(x_0)\approx\frac{{1}}{{12h}}\big[-3f(x_0-h)-10f(x_0)+18f(x_0+h)-6f(x_0+2h)+f(x_0+3h)\big]}}
\]
Como es exacta hasta grado 4, el primer término de error es $O(h^4)$ (proporcional a $h^4f^{{(5)}}$).

b) $f'(0.4)$ con $h=0.2$ (nodos $0.2,\dots,1.0$):
\[
\frac{{-3(0.9798652)-10(0.9177710)+18(0.8080348)-6(0.6386093)+0.3843735}}{{2.4}}={num(q04,6)}
\]
$f'(0.8)$: con $h=0.2$ harían falta datos en $x=1.2$ y $1.4$, que no existen; se usa $h=-0.2$ (nodos $1.0,\ 0.8,\ 0.6,\ 0.4,\ 0.2$):
\[
\frac{{-3(0.3843735)-10(0.6386093)+18(0.8080348)-6(0.9177710)+0.9798652}}{{-2.4}}={num(q08,6)}
\]
""")

# 14. Burden 4.1 29 (paso óptimo de la centrada)
eps, M = 5e-7, 1.
hopt = (3 * eps / M) ** (1 / 3); eh = eps / hopt + hopt ** 2 / 6 * M
f14 = lambda x: np.round(np.sin(x), 6)       # valores redondeados a 6 decimales: error <= 5e-7
tab14 = [(h, (f14(.9 + h) - f14(.9 - h)) / (2 * h)) for h in (.1, .01, hopt, .001, .0001)]
ej("Burden 4.1 29",
r"""
Al aproximar $f'(x_0)$ con la diferencia centrada $\dfrac{\tilde f(x_0+h)-\tilde f(x_0-h)}{2h}$, donde los valores $\tilde f$ tienen un error de redondeo de a lo sumo $\varepsilon$, el error total está acotado por
\[
e(h)=\frac{\varepsilon}{h}+\frac{h^2}{6}M,
\]
donde $M$ es una cota de $|f'''|$.

a) Explique el origen de cada término y demuestre que $e(h)$ tiene su mínimo en $h=\sqrt[3]{3\varepsilon/M}$.

b) Para $f(x)=\sin x$ en $x_0=0.9$, con valores de la función redondeados a 6 decimales ($\varepsilon=5\times10^{-7}$) y $M=1$, calcule el paso óptimo y la cota del error correspondiente. Compruébelo calculando la derivada con $h=0.1$, $0.01$, $h_{\text{ópt}}$, $0.001$ y $0.0001$.
""", BU + "ejercicio 29 del conjunto 4.1, p. 185 (el inciso b se basa en el ejemplo 4 de la sección 4.1).",
rf"""
a) El primer término es el redondeo: cada valor tiene error $\le\varepsilon$, la diferencia tiene error $\le2\varepsilon$ y al dividir entre $2h$ queda $\varepsilon/h$, que crece cuando $h\to0$. El segundo es el truncamiento de la fórmula ($h^2f'''/6$), que decrece cuando $h\to0$.
\[
e'(h)=-\frac{{\varepsilon}}{{h^2}}+\frac{{hM}}{{3}}=0\ \Rightarrow\ h^3=\frac{{3\varepsilon}}{{M}}\ \Rightarrow\ h=\sqrt[3]{{3\varepsilon/M}},
\]
y como $e''(h)=\frac{{2\varepsilon}}{{h^3}}+\frac{{M}}{{3}}>0$, es un mínimo.

b) $h_{{\text{{ópt}}}}=\sqrt[3]{{3(5\times10^{{-7}})}}={num(hopt,5)}$ y $e(h_{{\text{{ópt}}}})={sig(eh,2)}$. Con valores redondeados a 6 decimales (exacta: $\cos0.9={num(np.cos(.9),7)}$):
\[
\begin{{array}}{{ccc}} h & \text{{aprox.}} & \text{{error}}\\ \hline
""" + r"\\ ".join(f"{num(h,5)} & {num(d,7)} & {sig(abs(d-np.cos(.9)),2)}" for h, d in tab14) + r"""
\end{array}
\]
El error baja al reducir $h$ hasta cerca de $h_{\text{ópt}}$ y luego vuelve a crecer por el redondeo: reducir el paso no siempre mejora la derivada.
""")

# 15. Burden 4.1 24
eps15 = 5e-7; M15 = np.exp(.1); hop15 = 2 * np.sqrt(eps15 / M15)
ej("Burden 4.1 24",
r"""
a) Analice los errores de redondeo de la fórmula hacia adelante
\[
f'(x_0)=\frac{f(x_0+h)-f(x_0)}{h}-\frac h2f''(\xi_0),
\]
suponiendo que cada valor de $f$ tiene un error de redondeo de a lo sumo $\varepsilon$ y que $|f''|\le M$. Escriba la cota del error total y encuentre el paso $h>0$ que la minimiza.

b) Aplíquelo a $f(x)=e^x$ en $x_0=0$, con valores redondeados a 6 decimales ($\varepsilon=5\times10^{-7}$) y $h\le0.1$ (tome $M=e^{0.1}$).
""", BU + "ejercicio 24 del conjunto 4.1, p. 184 (el inciso b se adaptó a otra función).",
rf"""
a) Si $\tilde f=f+e$ con $|e|\le\varepsilon$:
\[
\left|f'(x_0)-\frac{{\tilde f(x_0+h)-\tilde f(x_0)}}{{h}}\right|\le\frac{{2\varepsilon}}{{h}}+\frac{{h}}{{2}}M=e(h).
\]
$e'(h)=-\dfrac{{2\varepsilon}}{{h^2}}+\dfrac M2=0\Rightarrow\boxed{{h_{{\text{{ópt}}}}=2\sqrt{{\varepsilon/M}}}}$, y el error mínimo es $e(h_{{\text{{ópt}}}})=2\sqrt{{\varepsilon M}}$.

b) $h_{{\text{{ópt}}}}=2\sqrt{{5\times10^{{-7}}/{num(M15,4)}}}={num(hop15,6)}$ y $e(h_{{\text{{ópt}}}})={sig(2*np.sqrt(eps15*M15),2)}$.

Comparado con la centrada (ejercicio del paso óptimo $\sqrt[3]{{3\varepsilon/M}}\approx10^{{-2}}$), la fórmula hacia adelante necesita un paso más pequeño y, aun así, su mejor error ($\approx10^{{-3}}$) es mucho mayor: el truncamiento $O(h)$ obliga a reducir $h$ y el redondeo crece como $1/h$.
""")

# ================================================================== CÓDIGO
os.makedirs(CARPETA, exist_ok=True)
def programa(nombre, texto):
    with open(f"{CARPETA}/{nombre}", "w") as f:
        f.write(texto.lstrip())
    return ejecutar(CARPETA, nombre)

x16 = np.array([1, 1.5, 1.6, 2.5, 3.5]); y16 = np.array([.6767, .3734, .3261, .08422, .01596])
assert np.allclose(5 * np.exp(-2 * x16) * x16, y16, atol=5e-5)
out = programa("U5-derivada-desigual.py", r'''
# Primera derivada de datos con espaciamiento desigual (Chapra, ec. 23.9;
# problema 23.11). En cada punto se usa la parábola por tres puntos vecinos.
import numpy as np


def derivada_3puntos(x0, x1, x2, f0, f1, f2, x):
    """Derivada en x de la parábola por los tres puntos (ec. 23.9)."""
    return (f0 * (2 * x - x1 - x2) / ((x0 - x1) * (x0 - x2))
            + f1 * (2 * x - x0 - x2) / ((x1 - x0) * (x1 - x2))
            + f2 * (2 * x - x0 - x1) / ((x2 - x0) * (x2 - x1)))


def derivada_desigual(x, y):
    """Interiores: puntos i-1, i, i+1; extremos: tres primeros o últimos."""
    n = len(x)
    if n < 3:
        raise ValueError("se necesitan al menos tres puntos")
    d = np.empty(n)
    for i in range(n):
        k = min(max(i - 1, 0), n - 3)
        d[i] = derivada_3puntos(x[k], x[k + 1], x[k + 2],
                                y[k], y[k + 1], y[k + 2], x[i])
    return d


x = np.array([1, 1.5, 1.6, 2.5, 3.5])
y = np.array([0.6767, 0.3734, 0.3261, 0.08422, 0.01596])
d = derivada_desigual(x, y)
verdadera = 5 * np.exp(-2 * x) * (1 - 2 * x)     # derivada de 5 x e^(-2x)
print("   x     f'(aprox)   f'(verdadera)   et (%)")
for xi, di, vi in zip(x, d, verdadera):
    e = abs((vi - di) / vi) * 100
    print(f"{xi:5.2f}  {di:10.5f}  {vi:12.5f}  {e:8.2f}")
# np.gradient también admite x desigual (equivale en los interiores)
print("np.gradient:", np.round(np.gradient(y, x, edge_order=2), 5))
''')
dd16 = deriv_desigual(x16, y16); assert f"{dd16[2]:10.5f}" in out
ej("Chapra 23.11",
r"""
Escriba un programa en Python que obtenga estimaciones de la primera derivada para datos espaciados irregularmente, usando en cada punto la derivada de la parábola que pasa por tres puntos vecinos:
""" + EC239 + r"""
Pruébelo con los datos siguientes, generados con $f(x)=5e^{-2x}x$, y compare con las derivadas verdaderas:
""" + datos(x16, y16, d=5) + "\n",
CH + "problema 23.11, p. 524 (ecuación 23.9, p. 520).",
codigo("U5-derivada-desigual.py") + salida("U5-derivada-desigual.py") + r"""
$f'(x)=5e^{-2x}(1-2x)$. Las estimaciones son buenas donde los puntos están juntos ($x=1.5$ y $1.6$, error menor que 1~\%), regulares en $x=1$ y malas en $x=2.5$ y $x=3.5$ (en este último punto incluso el signo es incorrecto): allí la parábola se ajusta sobre intervalos largos de una función exponencial. En los interiores, \texttt{np.gradient} con $x$ desigual da el mismo resultado que la ecuación 23.9.
""")

out = programa("U5-comparar-formulas.py", r'''
# Comparación de diferencias finitas de segundo orden (Chapra, problema 23.19)
# f(x) = e^(-2x) - x en x = 2, con dx desde 0.5 hasta 0.01
import numpy as np

f = lambda x: np.exp(-2 * x) - x
x0 = 2.0
exacta = -2 * np.exp(-2 * x0) - 1
print(f"Derivada exacta: {exacta:.8f}")
print("   dx      centrada     adelante      atrás")
dxs = np.arange(0.5, 0.0099, -0.01)
cen, ade, atr = [], [], []
for dx in dxs:
    cen.append((f(x0 + dx) - f(x0 - dx)) / (2 * dx))
    ade.append((-f(x0 + 2 * dx) + 4 * f(x0 + dx) - 3 * f(x0)) / (2 * dx))
    atr.append((3 * f(x0) - 4 * f(x0 - dx) + f(x0 - 2 * dx)) / (2 * dx))
for k in list(range(0, len(dxs) - 1, 7)) + [len(dxs) - 1]:
    print(f"{dxs[k]:5.2f}  {cen[k]:11.8f}  {ade[k]:11.8f}  {atr[k]:11.8f}")
# Gráfica:
# import matplotlib.pyplot as plt
# plt.plot(dxs, cen, dxs, ade, dxs, atr); plt.axhline(exacta); plt.show()
''')
ej("Chapra 23.19",
r"""
Se quieren comparar las aproximaciones de segundo orden, $O(\Delta x^2)$, hacia adelante, hacia atrás y centradas de la primera derivada de $f(x)=e^{-2x}-x$ en $x=2$.

a) Calcule el valor exacto de la derivada.

b) Escriba un programa en Python que calcule las tres aproximaciones empezando con $\Delta x=0.5$ y disminuyendo en pasos de $0.01$ hasta $\Delta x=0.01$.

c) Muestre una tabla con algunos valores y grafique las tres aproximaciones contra $\Delta x$ junto con el valor exacto. ¿Qué fórmula converge más rápido?
""", CH + "problema 23.19, p. 525.",
r"$f'(x)=-2e^{-2x}-1$, así que $f'(2)=-2e^{-4}-1=" + num(-2 * np.exp(-4) - 1, 8) + "$.\n\n" + codigo("U5-comparar-formulas.py") + salida("U5-comparar-formulas.py") + r"""
Las tres convergen al valor exacto con error $O(\Delta x^2)$. La centrada tiene el menor error para cada $\Delta x$ (su coeficiente es $\Delta x^2/6$ frente a $\Delta x^2/3$ de las otras dos). La hacia adelante y la hacia atrás se acercan por lados opuestos, porque su término de error tiene signos contrarios.
""")

out = programa("U5-redondeo.py", r'''
# Error de redondeo en la diferencia hacia adelante (Burden, ejercicio 27, 4.1)
# f'(x) ~ (f(x + 10^-n) - f(x)) / 10^-n  para n = 1, ..., 20
import numpy as np

f, x = np.exp, 1.0
exacta = np.exp(1.0)
print(" n      h         aprox.            error")
for n in range(1, 21):
    h = 10.0 ** (-n)
    aprox = (f(x + h) - f(x)) / h
    print(f"{n:2d}  {h:8.0e}  {aprox:16.12f}  {abs(aprox - exacta):10.2e}")
''')
lin = [l.split() for l in out.splitlines()[1:]]; errs = np.array([float(l[3]) for l in lin]); nmin = int(lin[int(errs.argmin())][0])
ej("Burden 4.1 27",
r"""
La derivada de $f$ en $x$ se define como $f'(x)=\lim_{h\to0}\dfrac{f(x+h)-f(x)}{h}$. Escriba un programa en Python que, para $f(x)=e^x$ y $x=1$, calcule las aproximaciones
\[
f'_n(x)=\frac{f(x+10^{-n})-f(x)}{10^{-n}},\qquad n=1,2,\dots,20,
\]
y su error. Describa lo que sucede y explique por qué.
""", BU + "ejercicio 27 del conjunto 4.1, p. 185 (con la función elegida $f(x)=e^x$).",
codigo("U5-redondeo.py") + salida("U5-redondeo.py") + rf"""
Al principio el error baja en proporción a $h$ (truncamiento $O(h)$). El mejor resultado se obtiene con $n={nmin}$ ($h\approx10^{{-8}}$, del orden de $\sqrt{{\epsilon_{{\text{{máq}}}}}}$, con $\epsilon_{{\text{{máq}}}}\approx2.2\times10^{{-16}}$). Después el error crece: $f(x+h)$ y $f(x)$ son casi iguales y su resta pierde cifras significativas (cancelación), y ese error se divide entre un $h$ cada vez menor. Desde $n=16$, $x+h$ es igual a $x$ en punto flotante y la aproximación da 0. Ilustra que la derivación numérica es inestable frente al redondeo.
""")

x19 = np.arange(11.); y19 = np.array([1.4, 2.1, 3.3, 4.8, 6.8, 6.6, 8.6, 7.5, 8.9, 10.9, 10])
out = programa("U5-derivadas-tabla.py", r'''
# Primera y segunda derivadas O(h^2) en los puntos interiores de una tabla
# (Chapra, problema 23.18)
import numpy as np

x = np.arange(0, 11.0)
y = np.array([1.4, 2.1, 3.3, 4.8, 6.8, 6.6, 8.6, 7.5, 8.9, 10.9, 10])
h = x[1] - x[0]

d1 = (y[2:] - y[:-2]) / (2 * h)                 # centrada O(h^2)
d2 = (y[2:] - 2 * y[1:-1] + y[:-2]) / h**2      # centrada O(h^2)
print("  x     y      dy/dx    d2y/dx2")
for xi, yi, a, b in zip(x[1:-1], y[1:-1], d1, d2):
    print(f"{xi:3.0f}  {yi:5.1f}  {a:8.3f}  {b:8.3f}")
# Comprobación con np.diff y np.gradient
print(np.allclose(d1, np.gradient(y, h)[1:-1]),
      np.allclose(d2, np.diff(y, 2) / h**2))
''')
assert "True True" in out
ej("Chapra 23.18",
r"""
Escriba un programa en Python que calcule, con diferencias finitas centradas de segundo orden, $O(\Delta x^2)$, la primera y la segunda derivadas en cada valor de $x$ de la tabla siguiente, excepto en los dos extremos. Use operaciones vectorizadas de NumPy (sin ciclos) y compruebe los resultados con \texttt{np.gradient} y \texttt{np.diff}.
""" + datos(x19, y19, d=1) + "\n",
CH + "problema 23.18, p. 524 (en el libro, con el comando \\texttt{diff} de MATLAB).",
codigo("U5-derivadas-tabla.py") + salida("U5-derivadas-tabla.py") + r"""
Los datos tienen ruido: la primera derivada es casi siempre positiva (la tendencia crece cerca de 1 por unidad de $x$), pero la segunda derivada oscila con valores grandes de signo alternado. Derivar datos con ruido amplifica el ruido, y más aún en la segunda derivada. En estos casos conviene suavizar o ajustar una curva (regresión) antes de derivar.
""")

out = programa("U5-cohete.py", r'''
# Cohete: distancia, aceleración y sobreaceleración (Chapra, problema 24.45)
import numpy as np


def v(t):
    t = np.asarray(t, float)
    return np.where(t <= 10, 11 * t**2 - 5 * t,
           np.where(t <= 20, 1100 - 5 * t, 50 * t + 2 * (t - 20)**2))


def simpson13(y, h):
    return h / 3 * (y[0] + 4 * np.sum(y[1:-1:2])
                    + 2 * np.sum(y[2:-1:2]) + y[-1])


t = np.linspace(0, 30, 31)          # h = 1 s, n = 30 (par)
h = t[1] - t[0]
y = v(t)
print(f"Distancia (Simpson 1/3, n = 30): {simpson13(y, h):.2f} m")

a = np.gradient(y, h, edge_order=2)          # dv/dt, O(h^2)
j = np.gradient(a, h, edge_order=2)          # d2v/dt2 (sobreaceleración)
print("  t      v        a       sobreacel.")
for k in [0, 5, 9, 10, 11, 15, 19, 20, 21, 25, 30]:
    print(f"{t[k]:4.0f}  {y[k]:7.1f}  {a[k]:8.2f}  {j[k]:9.2f}")
''')
v20 = lambda t: np.where(t <= 10, 11 * t ** 2 - 5 * t, np.where(t <= 20, 1100 - 5 * t, 50 * t + 2 * (t - 20) ** 2))
D20 = quad(lambda t: float(v20(t)), 0, 10)[0] + quad(lambda t: float(v20(t)), 10, 20)[0] + quad(lambda t: float(v20(t)), 20, 30)[0]
assert abs(D20 - (11000 / 3 - 250 + 10250 + 12500 + 2000 / 3)) < 1e-6 and f"{D20:.2f}" in out
ej("Chapra 24.45",
r"""
La velocidad vertical de un cohete (m/s) es
\[
v(t)=\begin{cases}11t^2-5t, & 0\le t\le10,\\ 1100-5t, & 10\le t\le20,\\ 50t+2(t-20)^2, & 20\le t\le30.\end{cases}
\]
Escriba un programa en Python que a) calcule la distancia vertical recorrida entre $t=0$ y $t=30$ s con la regla de Simpson 1/3 de aplicación múltiple ($h=1$ s), y b) use diferenciación numérica de $O(h^2)$ para estimar la aceleración $dv/dt$ y la sobreaceleración (\emph{jerk}) $d^2v/dt^2$ para $t=0$ a 30 s. La sobreaceleración es importante porque está relacionada con lesiones como el traumatismo cervical.
""", CH + "problema 24.45, p. 540.",
codigo("U5-cohete.py") + salida("U5-cohete.py") + rf"""
a) La distancia exacta es $\left(\tfrac{{11000}}{{3}}-250\right)+10250+\left(12500+\tfrac{{2000}}{{3}}\right)={num(D20,2)}$ m. Simpson con $h=1$ la reproduce exactamente porque cada tramo es un polinomio de grado $\le2$ y los cambios de tramo ($t=10$ y $t=20$) caen en nodos pares.

b) La aceleración teórica es $22t-5$ (hasta 205 m/s$^2$ en $t=10$), luego $-5$ y luego $50+4(t-20)$. En $t=10$ y $t=20$ la velocidad cambia de fórmula bruscamente: la aceleración salta (en $t=10$ pasa de 215 a $-5$ m/s$^2$ y la diferencia centrada da un promedio, 99.5) y la sobreaceleración calculada toma valores grandes y sin sentido físico cerca de esos instantes (en teoría es infinita en el salto). Lejos de esos puntos, las diferencias finitas reproducen los valores teóricos ($22$, $0$ y $4$ m/s$^3$).
""")

# ================================================================== APLICACIÓN
# 21. Chapra 23.9
t21 = np.arange(0, 126, 25.); y21 = np.array([0, 32, 58, 78, 92, 100.])
v21 = deriv_tabla(t21, y21); a21 = deriv2_tabla(t21, y21)
ej("Chapra 23.9",
r"""
Para un cohete se recabaron los datos siguientes de distancia recorrida contra tiempo:
""" + datos(t21, y21, r"t\ (\mathrm{s})", r"y\ (\mathrm{km})") + r"""
Use diferenciación numérica de $O(h^2)$ para estimar la velocidad y la aceleración del cohete en cada instante (fórmulas centradas en los puntos interiores; hacia adelante y hacia atrás en los extremos).
""", CH + "problema 23.9, p. 524.",
r"""
$h=25$ s. Velocidad: adelante $\dfrac{-y_{2}+4y_{1}-3y_0}{2h}$, centrada $\dfrac{y_{i+1}-y_{i-1}}{2h}$, atrás $\dfrac{3y_n-4y_{n-1}+y_{n-2}}{2h}$. Aceleración: adelante $\dfrac{2y_0-5y_1+4y_2-y_3}{h^2}$, centrada $\dfrac{y_{i+1}-2y_i+y_{i-1}}{h^2}$ y atrás análoga.
\[
\begin{array}{c|cccccc}
t\ (\mathrm{s}) & """ + " & ".join(num(v) for v in t21) + r"""\\ \hline
v\ (\mathrm{km/s}) & """ + " & ".join(num(v, 3) for v in v21) + r"""\\
a\ (\mathrm{km/s^2}) & """ + " & ".join(num(v, 5) for v in a21) + r"""
\end{array}
\]
Por ejemplo, $v(50)=\dfrac{78-32}{50}=0.92$ km/s y $a(50)=\dfrac{78-2(58)+32}{625}=-0.0096$ km/s$^2$. La velocidad disminuye todo el tiempo (de 1.4 a 0.2 km/s): el cohete desacelera. La aceleración es negativa y casi constante, unos $-0.01$ km/s$^2\approx-10$ m/s$^2$, del orden de la gravedad.
""")

# 22. Chapra 24.6
d22 = lagrange_deriv(0, 1, 3, .06, .32, .6, 0)          # 1e-6 g/cm3 por cm
J22 = -1.52e-6 * d22 * 1e-6                             # g/(cm2 s)
A22 = 3.6e6 * 1e4; masa = -J22 * A22 * 365 * 86400      # g/año (sale hacia el agua)
ej("Chapra 24.6",
r"""
La primera ley de Fick establece que el flujo de masa es $J=-D\,\dfrac{dc}{dx}$ (g/(cm$^2\cdot$s)), donde $D$ es el coeficiente de difusión (cm$^2$/s), $c$ la concentración y $x$ la distancia (cm). Un ingeniero ambiental midió la concentración de un contaminante en los sedimentos del fondo de un lago ($x=0$ en la interfase sedimento-agua, y $x$ aumenta hacia abajo):
\[
\begin{array}{c|ccc} x\ (\mathrm{cm}) & 0 & 1 & 3\\ \hline c\ (10^{-6}\ \mathrm{g/cm^3}) & 0.06 & 0.32 & 0.6\end{array}
\]
Use la mejor técnica de diferenciación disponible para estimar $dc/dx$ en $x=0$. Con esa estimación calcule el flujo de masa del contaminante desde los sedimentos hacia el agua ($D=1.52\times10^{-6}$ cm$^2$/s). Para un lago con $3.6\times10^6$ m$^2$ de sedimentos, ¿cuánto contaminante pasa al lago en un año?
""", CH + "problema 24.6, p. 534.",
r"Los puntos no están igualmente espaciados; se usa la derivada de la parábola por los tres puntos (ecuación 23.9 de Chapra):" + "\n" + EC239 + rf"""
En $x=0$ con $x_0=0$, $x_1=1$, $x_2=3$:
\[
\frac{{dc}}{{dx}}\Big|_0=0.06\frac{{0-1-3}}{{(-1)(-3)}}+0.32\frac{{0-0-3}}{{(1)(-2)}}+0.6\frac{{0-0-1}}{{(3)(2)}}={num(d22,4)}\times10^{{-6}}\ \mathrm{{g/cm^4}}
\]
$J=-1.52\times10^{{-6}}({num(d22,4)}\times10^{{-6}})={sig(J22,4)}$ g/(cm$^2\cdot$s). El signo negativo indica que la masa se mueve hacia $x$ decreciente, es decir, de los sedimentos hacia el agua.

Área: $3.6\times10^6$ m$^2=3.6\times10^{{10}}$ cm$^2$; un año $=3.1536\times10^7$ s:
\[
M=|J|\,A\,t={sig(-J22,4)}(3.6\times10^{{10}})(3.1536\times10^7)\approx\boxed{{{num(masa/1000,2)}\ \text{{kg/año}}}}
\]
""")

# 23. Chapra 24.31
t23 = np.array([0, .1, .2, .3, .5, .7]); i23 = np.array([0, .16, .32, .56, .84, 2.])
d23 = deriv_desigual(t23, i23); V23 = 4 * d23
assert np.allclose(d23[1:-1], np.gradient(i23, t23)[1:-1])
ej("Chapra 24.31",
r"""
La ley de Faraday da la caída de voltaje en un inductor: $V_L=L\,\dfrac{di}{dt}$, donde $V_L$ es la caída de voltaje (V), $L$ la inductancia (H), $i$ la corriente (A) y $t$ el tiempo (s). Determine la caída de voltaje en función del tiempo con los datos siguientes, para una inductancia de 4 H:
\[
\begin{array}{c|cccccc} t\ (\mathrm{s}) & 0 & 0.1 & 0.2 & 0.3 & 0.5 & 0.7\\ \hline i\ (\mathrm{A}) & 0 & 0.16 & 0.32 & 0.56 & 0.84 & 2.0\end{array}
\]
""", CH + "problema 24.31, p. 538.",
r"Los últimos datos no están igualmente espaciados, así que en cada punto se usa la derivada de la parábola por tres puntos vecinos (ecuación 23.9 de Chapra; en los extremos, los tres primeros o los tres últimos):" + "\n" + EC239 + r"""
\[
\begin{array}{c|cccccc}
t\ (\mathrm{s}) & """ + " & ".join(num(v, 1) for v in t23) + r"""\\ \hline
di/dt\ (\mathrm{A/s}) & """ + " & ".join(num(v, 3) for v in d23) + r"""\\
V_L=4\,di/dt\ (\mathrm{V}) & """ + " & ".join(num(v, 2) for v in V23) + r"""
\end{array}
\]
Por ejemplo, en $t=0.2$ (espaciamiento igual): $\dfrac{di}{dt}=\dfrac{0.56-0.16}{0.2}=2$ A/s y $V_L=8$ V. En $t=0.3$, con $0.2$, $0.3$ y $0.5$ (desiguales), la ecuación 23.9 da """ + num(d23[3], 3) + r""" A/s. La corriente crece cada vez más rápido al final, y el voltaje inducido aumenta mucho; el valor en $t=0.7$ es el menos confiable (extremo y paso grande).
""")

# 24. Burden 4.1 26
t24 = np.array([1, 1.01, 1.02, 1.03, 1.04]); i24 = np.array([3.10, 3.12, 3.14, 3.18, 3.24]); L24, R24 = .98, .142
d24 = deriv_tabla(t24, i24); E24 = L24 * d24 + R24 * i24
ej("Burden 4.1 26",
r"""
En un circuito con voltaje aplicado $\mathcal E(t)$ e inductancia $L$, la primera ley de Kirchhoff da
\[
\mathcal E(t)=L\frac{di}{dt}+Ri,
\]
donde $R$ es la resistencia e $i$ la corriente. Se midió la corriente:
\[
\begin{array}{c|ccccc} t\ (\mathrm{s}) & 1.00 & 1.01 & 1.02 & 1.03 & 1.04\\ \hline i\ (\mathrm{A}) & 3.10 & 3.12 & 3.14 & 3.18 & 3.24\end{array}
\]
Con $L=0.98$ H y $R=0.142\ \Omega$, aproxime $\mathcal E(t)$ en $t=1.00$, $1.01$, $1.02$, $1.03$ y $1.04$ usando fórmulas de tres puntos ($O(h^2)$).
""", BU + "ejercicio 26 del conjunto 4.1, pp. 184--185 (en la tabla del libro la última columna aparece como «1.0»; según el enunciado es 1.04).",
r"""
$h=0.01$ s. En $t=1.00$ se usa la fórmula hacia adelante $\dfrac{-3i_0+4i_1-i_2}{2h}$; en $t=1.04$, hacia atrás $\dfrac{3i_4-4i_3+i_2}{2h}$, y en los interiores, la centrada.
\[
\begin{array}{c|ccccc}
t & """ + " & ".join(num(v, 2) for v in t24) + r"""\\ \hline
di/dt\ (\mathrm{A/s}) & """ + " & ".join(num(v, 2) for v in d24) + r"""\\
\mathcal E=0.98\,di/dt+0.142\,i\ (\mathrm{V}) & """ + " & ".join(num(v, 4) for v in E24) + r"""
\end{array}
\]
Por ejemplo, en $t=1.02$: $\dfrac{di}{dt}=\dfrac{3.18-3.12}{0.02}=3$ A/s y $\mathcal E=0.98(3)+0.142(3.14)=""" + num(E24[2], 4) + r"""$ V. El término inductivo domina; como los datos tienen solo dos decimales, las derivadas son poco precisas (un error de $0.005$ A en $i$ produce hasta $0.5$ A/s de error en $di/dt$).
""")

# 25. Chapra 24.40
t25 = np.arange(0, 26, 5.); T25 = np.array([80, 44.5, 30, 24.1, 21.7, 20.7]); Ta = 20
d25 = deriv_tabla(t25, T25); X25 = T25 - Ta
k0 = -np.sum(X25 * d25) / np.sum(X25 ** 2)
b1, b0 = np.polyfit(X25, d25, 1)
ej("Chapra 24.40",
r"""
La tasa de enfriamiento de un cuerpo se expresa con la ley de Newton del enfriamiento,
\[
\frac{dT}{dt}=-k(T-T_a),
\]
donde $T$ es la temperatura del cuerpo (°C), $T_a$ la del medio (°C) y $k$ una constante (por minuto). Una bola de metal calentada a 80 °C se sumerge en agua a $T_a=20$ °C:
\[
\begin{array}{c|cccccc} t\ (\mathrm{min}) & 0 & 5 & 10 & 15 & 20 & 25\\ \hline T\ (^\circ\mathrm{C}) & 80 & 44.5 & 30.0 & 24.1 & 21.7 & 20.7\end{array}
\]
Use diferenciación numérica de $O(h^2)$ para determinar $dT/dt$ en cada tiempo. Grafique $dT/dt$ contra $T-T_a$ y use regresión lineal (recta por el origen) para evaluar $k$.
""", CH + "problema 24.40, p. 539.",
r"""
$h=5$ min; adelante en $t=0$, centrada en los interiores y atrás en $t=25$:
\[
\begin{array}{c|cccccc}
t & """ + " & ".join(num(v) for v in t25) + r"""\\ \hline
T-T_a & """ + " & ".join(num(v, 1) for v in X25) + r"""\\
dT/dt\ (^\circ\mathrm{C/min}) & """ + " & ".join(num(v, 3) for v in d25) + r"""
\end{array}
\]
Recta por el origen $y=-kx$ con $x=T-T_a$, $y=dT/dt$: minimizando $\sum(y_i+kx_i)^2$,
\[
k=-\frac{\sum x_iy_i}{\sum x_i^2}=-\frac{""" + num(np.sum(X25 * d25), 3) + "}{" + num(np.sum(X25 ** 2), 2) + r"}=\boxed{" + num(k0, 4) + r"""\ \mathrm{min^{-1}}}
\]
(con una recta con intercepto: pendiente $""" + num(b1, 4) + r"""$ e intercepto $""" + num(b0, 3) + r"""$, cercano a cero, como predice el modelo). El primer punto pesa mucho, porque la diferencia hacia adelante en $t=0$ es la menos exacta en la zona de enfriamiento rápido; aun así los puntos quedan cerca de una recta, lo que confirma la ley de Newton.
""")

# 26. Burden 4.1 25
t26 = np.array([0, 3, 5, 8, 10, 13.]); s26 = np.array([0, 225, 383, 623, 742, 993.])
d26 = deriv_desigual(t26, s26)
ej("Burden 4.1 25",
r"""
Se cronometra un automóvil que viaja por una carretera recta. Las posiciones (en pies) en varios instantes (en segundos) son:
\[
\begin{array}{c|cccccc} t\ (\mathrm{s}) & 0 & 3 & 5 & 8 & 10 & 13\\ \hline d\ (\mathrm{ft}) & 0 & 225 & 383 & 623 & 742 & 993\end{array}
\]
Estime la rapidez en cada instante de la tabla. Como los tiempos no están igualmente espaciados, use la derivada de la parábola que pasa por tres puntos vecinos:
""" + EC239 + "\n",
BU + "ejercicio 25 del conjunto 4.1, p. 184.",
r"""
En los puntos interiores se usan $t_{i-1}$, $t_i$, $t_{i+1}$; en $t=0$, los tres primeros, y en $t=13$, los tres últimos. Por ejemplo, en $t=3$ (puntos $0$, $3$, $5$):
\[
d'(3)\approx0\cdot\frac{6-3-5}{(0-3)(0-5)}+225\,\frac{6-0-5}{(3-0)(3-5)}+383\,\frac{6-0-3}{(5-0)(5-3)}=""" + num(d26[1], 2) + r"""\ \text{ft/s}.
\]
\[
\begin{array}{c|cccccc}
t\ (\mathrm{s}) & """ + " & ".join(num(v) for v in t26) + r"""\\ \hline
v\ (\mathrm{ft/s}) & """ + " & ".join(num(v, 1) for v in d26) + r"""
\end{array}
\]
En los puntos interiores la rapidez queda entre unos 68 y 80 ft/s (unas 46 a 54 mi/h). Los extremos son los menos confiables: en $t=13$ la parábola por $t=8$, 10 y 13 da un valor de 98 ft/s que no es creíble, porque el recorrido entre 10 y 13 s ($251$ ft en 3 s, unos 84 ft/s de promedio) es mucho mayor que entre 8 y 10 s (119 ft en 2 s): la curvatura de esa parábola exagera la pendiente final. (En el ejercicio de trazadores de la unidad 4 se dan velocidades medidas para un recorrido parecido: 75, 77, 80, 74 y 72 ft/s en $t=0$, 3, 5, 8 y 13; hasta $t=8$ las estimaciones se parecen.)
""")

# 27. Chapra 24.26
d27 = (-15 + 4 * 17 - 3 * 20) / (2 * .08); k27 = -60 / d27
ej("Chapra 24.26",
r"""
El flujo de calor a través de una pared se calcula con la ley de Fourier, $J=-k\,\dfrac{dT}{dx}$, donde $J$ está en W/m$^2$, $k$ es la conductividad térmica (W/(°C$\cdot$m)), $T$ la temperatura (°C) y $x$ la distancia (m) a lo largo de la trayectoria del flujo. Se midieron las temperaturas siguientes desde la superficie ($x=0$) de una pared de piedra:
\[
\begin{array}{c|ccc} x\ (\mathrm{m}) & 0 & 0.08 & 0.16\\ \hline T\ (^\circ\mathrm{C}) & 20 & 17 & 15\end{array}
\]
Si el flujo en $x=0$ es de 60 W/m$^2$, calcule $k$. Use la mejor fórmula de diferencias disponible.
""", CH + "problema 24.26, p. 538.",
rf"""
En $x=0$ (extremo) la mejor opción con tres puntos equiespaciados es la diferencia hacia adelante de $O(h^2)$, con $h=0.08$ m:
\[
\frac{{dT}}{{dx}}\Big|_0\approx\frac{{-T_2+4T_1-3T_0}}{{2h}}=\frac{{-15+4(17)-3(20)}}{{0.16}}={num(d27,3)}\ ^\circ\mathrm{{C/m}}
\]
\[
k=-\frac{{J}}{{dT/dx}}=-\frac{{60}}{{{num(d27,3)}}}=\boxed{{{num(k27,3)}\ \mathrm{{W/(^\circ C\cdot m)}}}}
\]
Con la fórmula de $O(h)$, $\dfrac{{17-20}}{{0.08}}=-37.5$ °C/m, se obtendría $k=1.6$: una diferencia de 17~\%, que muestra la ventaja de la fórmula de mayor orden. El valor es típico de la piedra (del orden de 1 a 3 W/(°C$\cdot$m)).
""")

# ------------------------------------------------------------------ SALIDA
if __name__ == "__main__":
    escribir(EJ, BANCO, "deriv", "Derivación numérica: diferencias finitas",
             {"basico": [1, 2, 3, 4, 5], "intermedio": [6, 7, 8, 9, 10],
              "avanzado": [11, 12, 13, 14, 15], "codigo": [16, 17, 18, 19, 20],
              "aplicacion": [21, 22, 23, 24, 25, 26, 27]}, "gen_derivacion.py")
    print(len(EJ), "ejercicios")
