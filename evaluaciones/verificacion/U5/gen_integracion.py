"""Genera bancos/U5-integracion (ejercicios.tex y niveles.tex) y ejecuta los programas de codigo/.
Ejecutar: python3 verificacion/U5/gen_integracion.py
Todas las cifras de las soluciones se calculan aquí con NumPy y se comparan con SciPy (quad)."""
import math
import numpy as np
from scipy.integrate import quad
from lib5 import *

BANCO = "U5-integracion"
CARPETA = f"{RAIZ}/bancos/{BANCO}/codigo"
EJ = []
def ej(com, enun, fuente, sol):
    EJ.append((com, enun.strip(), fuente, sol.strip()))
def codigo(f):
    return r"\VerbatimInput[fontsize=\small,frame=single]{\RaizBanco bancos/" + BANCO + "/codigo/" + f + "}"
def salida(f):
    return r"\VerbatimInput[fontsize=\small,frame=lines,label=Salida]{\RaizBanco bancos/" + BANCO + "/codigo/" + f.replace(".py", "-salida.txt") + "}"
def exacta(f, a, b, valor):
    """Comprueba un valor analítico con quad."""
    q = quad(f, a, b, limit=200)[0]
    assert abs(q - valor) < 1e-8 * max(1, abs(valor)), (q, valor)
    return valor
def fx(x, y, d=6):
    """Lista 'f(x0)=..., f(x1)=...'."""
    return ", ".join(rf"$f({num(a,6)})={num(b,d)}$" for a, b in zip(x, y))
def tabla_err(filas, vt, d=6):
    """filas = [(método, valor)] -> tabla con error relativo porcentual."""
    return (r"\[\begin{array}{lrr}\text{Método} & I & \varepsilon_t\ (\%)\\ \hline "
            + r"\\ ".join(rf"\text{{{m}}} & {num(v,d)} & {num(et(v,vt),4)}" for m, v in filas) + r"\end{array}\]")

TRAP = r"I\approx\frac{h}{2}\Big[f(x_0)+2\sum_{i=1}^{n-1}f(x_i)+f(x_n)\Big]"
S13 = r"I\approx\frac{h}{3}\Big[f(x_0)+4\sum_{i\ \text{impar}}f(x_i)+2\sum_{i\ \text{par}}f(x_i)+f(x_n)\Big]"
S38 = r"I\approx\frac{3h}{8}\big[f(x_0)+3f(x_1)+3f(x_2)+f(x_3)\big]"

# ================================================================== BÁSICO
# 1. Chapra 21.1
f1 = lambda x: 6 + 3 * np.cos(x); a, b = 0, np.pi / 2
v1 = exacta(f1, a, b, 3 * np.pi + 3)
r1 = [(f"Trapecio, $n={n}$", trap(valores(f1, a, b, n)[1], (b - a) / n)) for n in (1, 2, 4)]
r1 += [("Simpson 1/3, $n=2$", simp13(valores(f1, a, b, 2)[1], (b - a) / 2)),
       ("Simpson 1/3, $n=4$", simp13(valores(f1, a, b, 4)[1], (b - a) / 4))]
x14, y14 = valores(f1, a, b, 4)
ej("Chapra 21.1",
r"""
Evalúe la integral
\[
\int_0^{\pi/2}(6+3\cos x)\,dx
\]
a) en forma analítica; b) con una sola aplicación de la regla del trapecio; c) con la regla del trapecio de aplicación múltiple, con $n=2$ y $n=4$; d) con una sola aplicación de la regla de Simpson 1/3, y e) con la regla de Simpson 1/3 de aplicación múltiple, con $n=4$. Para los incisos b) a e) determine el error relativo porcentual verdadero con base en el resultado del inciso a).
""", CH + "problema 21.1, p. 491 (sin los incisos de Simpson 3/8).",
rf"""
a) $\displaystyle\int_0^{{\pi/2}}(6+3\cos x)\,dx=\big[6x+3\sin x\big]_0^{{\pi/2}}=3\pi+3={num(v1,6)}$.

Valores de la función con $h=\pi/8$ (sirven para todos los incisos): {fx(x14, y14)}.

b) $I=\dfrac{{\pi/2}}{{2}}\big[f(0)+f(\pi/2)\big]=\dfrac{{\pi}}{{4}}(9+6)={num(r1[0][1],6)}$.

c) Trapecio múltiple, ${TRAP}$: con $n=2$ ($h=\pi/4$) y $n=4$ ($h=\pi/8$).

d) $I=\dfrac{{h}}{{3}}\big[f(0)+4f(\pi/4)+f(\pi/2)\big]$ con $h=\pi/4$.

e) Simpson 1/3 múltiple con $n=4$, ${S13}$.
""" + tabla_err(r1, v1) + r"""
El error del trapecio baja a la cuarta parte cada vez que se duplica $n$ (es $O(h^2)$). Simpson 1/3 es mucho más exacta con el mismo número de evaluaciones.
""")

# 2. Burden 4.3 1a, 1d, 3, 5, 7
fa = lambda x: x ** 4; fd = lambda x: x ** 2 * np.exp(-x)
va = exacta(fa, .5, 1, (1 - .5 ** 5) / 5); vd = exacta(fd, 0, 1, 2 - 5 / np.e)
ta = (.5 / 2) * (fa(.5) + fa(1)); sa = (.25 / 3) * (fa(.5) + 4 * fa(.75) + fa(1))
td = (1 / 2) * (fd(0) + fd(1)); sd = (.5 / 3) * (fd(0) + 4 * fd(.5) + fd(1))
xx = np.linspace(0, 1, 100001)
M2d = np.max(np.abs(np.exp(-xx) * (xx ** 2 - 4 * xx + 2))); M4d = np.max(np.abs(np.exp(-xx) * (xx ** 2 - 8 * xx + 12)))
ej("Burden 4.3 1a 1d 3 5 7",
r"""
Aproxime las integrales
\[
\text{a) }\int_{0.5}^{1}x^4\,dx\qquad\qquad \text{b) }\int_0^1x^2e^{-x}\,dx
\]
con una sola aplicación de la regla del trapecio y con una sola aplicación de la regla de Simpson 1/3. Para cada aproximación, encuentre una cota del error con la fórmula del error de truncamiento y compárela con el error real.
""", BU + "ejercicios 1a, 1d, 3, 5 y 7 del conjunto 4.3, p. 202.",
rf"""
Errores de truncamiento: trapecio $E=-\dfrac{{(b-a)^3}}{{12}}f''(\xi)$; Simpson 1/3 $E=-\dfrac{{(b-a)^5}}{{2880}}f^{{(4)}}(\xi)$.

a) Exacta: $\dfrac{{1-0.5^5}}{{5}}={num(va,6)}$.
Trapecio: $\dfrac{{0.5}}{{2}}(0.0625+1)={num(ta,6)}$, error real ${num(abs(va-ta),6)}$. Como $f''=12x^2\le12$: cota $\dfrac{{0.5^3}}{{12}}(12)=0.125$.
Simpson ($h=0.25$): $\dfrac{{0.25}}{{3}}\big[0.0625+4(0.31640625)+1\big]={num(sa,6)}$, error real ${num(abs(va-sa),6)}$. Como $f^{{(4)}}=24$ es constante, la cota $\dfrac{{0.5^5}}{{2880}}(24)={num(.5**5/2880*24,6)}$ coincide con el error real.

b) Exacta: $\big[-e^{{-x}}(x^2+2x+2)\big]_0^1=2-5/e={num(vd,6)}$.
Trapecio: $\dfrac12\big[0+e^{{-1}}\big]={num(td,6)}$, error real ${num(abs(vd-td),6)}$. $f''(x)=e^{{-x}}(x^2-4x+2)$, $\max|f''|={num(M2d,4)}$ en $x=0$: cota $\dfrac{{1}}{{12}}({num(M2d,4)})={num(M2d/12,6)}$.
Simpson ($h=0.5$): $\dfrac{{0.5}}{{3}}\big[0+4({num(fd(.5),6)})+{num(fd(1),6)}\big]={num(sd,6)}$, error real ${num(abs(vd-sd),6)}$. $f^{{(4)}}(x)=e^{{-x}}(x^2-8x+12)$, $\max|f^{{(4)}}|={num(M4d,4)}$: cota $\dfrac{{1}}{{2880}}({num(M4d,4)})={num(M4d/2880,6)}$.

En los cuatro casos el error real es menor o igual que la cota.
""")
assert abs(va - ta) <= .125 and abs(vd - td) <= M2d / 12 and abs(vd - sd) <= M4d / 2880 and abs(abs(va - sa) - .5 ** 5 / 2880 * 24) < 1e-12

# 3. Burden 4.3 13 y 4.4 9
f1_13 = (6 * 2 / 2 - 4) / 4    # h=1: Simpson (1/3)(f0+4f1+f2)=2 y trapecio f0+f2=4
alfa = ((1.75 / 0.125) - 1 - 2 - 2 * 2.5) / 4
ej("Burden 4.3 13 y 4.4 9",
r"""
a) La regla del trapecio aplicada a $\int_0^2f(x)\,dx$ da el valor 4 y la regla de Simpson 1/3 da el valor 2. ¿Cuánto vale $f(1)$?

b) Suponga que $f(0)=1$, $f(0.5)=2.5$, $f(1)=2$ y $f(0.25)=f(0.75)=\alpha$. Encuentre $\alpha$ si la regla del trapecio de aplicación múltiple con $n=4$ da el valor $1.75$ para $\int_0^1f(x)\,dx$.
""", BU + "ejercicio 13 del conjunto 4.3, p. 202, y ejercicio 9 del conjunto 4.4, p. 210.",
rf"""
a) Trapecio con un segmento ($b-a=2$): $\dfrac{{2}}{{2}}\big[f(0)+f(2)\big]=4\Rightarrow f(0)+f(2)=4$.
Simpson 1/3 ($h=1$): $\dfrac{{1}}{{3}}\big[f(0)+4f(1)+f(2)\big]=2\Rightarrow 4+4f(1)=6\Rightarrow \boxed{{f(1)={num(f1_13)}}}$.

b) Con $h=0.25$:
\[
\frac{{0.25}}{{2}}\big[f(0)+2f(0.25)+2f(0.5)+2f(0.75)+f(1)\big]=0.125\big[1+2\alpha+5+2\alpha+2\big]
\]
\[
0.125(8+4\alpha)=1.75 .
\]
Entonces $8+4\alpha=14$ y $\boxed{{\alpha={num(alfa)}}}$.
""")
assert abs(f1_13 - .5) < 1e-12 and abs(alfa - 1.5) < 1e-12

# 4. Chapra 21.10
x4 = np.arange(6) / 10; y4 = np.array([1, 8, 4, 3.5, 5, 1.])
t4 = trap(y4, .1); s4, s4a, s4b = simp_mult(y4, .1)
ej("Chapra 21.10",
r"""
Evalúe la integral de los datos tabulados a continuación con a) la regla del trapecio de aplicación múltiple y b) las reglas de Simpson (1/3 y 3/8 combinadas, porque el número de segmentos es impar):
""" + datos(x4, y4) + "\n",
CH + "problema 21.10, p. 492.",
rf"""
Hay $n=5$ segmentos de ancho $h=0.1$.

a) ${TRAP}$:
\[
I=\frac{{0.1}}{{2}}\big[1+2(8+4+3.5+5)+1\big]=0.05(43)={num(t4,6)}
\]
b) Como $n$ es impar, se usa Simpson 1/3 en los dos primeros segmentos y Simpson 3/8 en los tres últimos:
\[
I_{{1/3}}=\frac{{0.1}}{{3}}\big[1+4(8)+4\big]={num(s4a,6)},\qquad I_{{3/8}}=\frac{{3(0.1)}}{{8}}\big[4+3(3.5)+3(5)+1\big]={num(s4b,6)}
\]
$I={num(s4a,6)}+{num(s4b,6)}=\boxed{{{num(s4,6)}}}$.

Los datos cambian bruscamente (sube de 1 a 8 en el primer intervalo), así que las dos estimaciones difieren bastante; ninguna puede considerarse exacta sin más datos.
""")

# 5. Chapra 21.11
x5 = np.arange(-2, 11, 2.); y5 = np.array([35, 5, -10, 2, 5, 3, 20.])
t5 = trap(y5, 2); s5 = simp13(y5, 2)
ej("Chapra 21.11",
r"""
Evalúe la integral de los datos que se tabulan en seguida con a) la regla del trapecio de aplicación múltiple y b) la regla de Simpson 1/3 de aplicación múltiple:
""" + datos(x5, y5) + "\n",
CH + "problema 21.11, p. 492.",
rf"""
Hay $n=6$ segmentos de ancho $h=2$ (par, así que basta Simpson 1/3).

a) $I=\dfrac{{2}}{{2}}\big[35+2(5-10+2+5+3)+20\big]=35+10+20=\boxed{{{num(t5,6)}}}$.

b) $I=\dfrac{{2}}{{3}}\big[35+4(5+2+3)+2(-10+5)+20\big]=\dfrac{{2}}{{3}}(85)=\boxed{{{num(s5,6)}}}$.

La diferencia entre las dos estimaciones (${num(abs(t5-s5),4)}$) indica que la curvatura de los datos es importante. Observe que el integrando toma valores negativos: la integral es un área con signo.
""")

# 6. Chapra 21.6
f6 = lambda x: x ** 2 * np.exp(x); v6 = exacta(f6, 0, 3, np.exp(3) * (9 - 6 + 2) - 2)
x6, y6 = valores(f6, 0, 3, 4); t6 = trap(y6, .75); s6 = simp13(y6, .75)
ej("Chapra 21.6",
r"""
Integre la función siguiente en forma analítica y numérica:
\[
\int_0^3x^2e^x\,dx
\]
Use la regla del trapecio y la regla de Simpson 1/3 de aplicación múltiple, ambas con $n=4$. Calcule los errores relativos porcentuales de los resultados numéricos.
""", CH + "problema 21.6, p. 491.",
rf"""
Analítica (integración por partes dos veces): $\displaystyle\int x^2e^x\,dx=e^x(x^2-2x+2)$, así que $I=e^3(5)-2={num(v6,6)}$.

Con $h=0.75$: {fx(x6, y6)}.

Trapecio: $I=\dfrac{{0.75}}{{2}}\big[f(0)+2(f(0.75)+f(1.5)+f(2.25))+f(3)\big]={num(t6,6)}$; \ $\varepsilon_t={num(et(t6,v6),3)}$~\%.

Simpson 1/3: $I=\dfrac{{0.75}}{{3}}\big[f(0)+4(f(0.75)+f(2.25))+2f(1.5)+f(3)\big]={num(s6,6)}$; \ $\varepsilon_t={num(et(s6,v6),3)}$~\%.

Con las mismas cinco evaluaciones, Simpson reduce el error unas {num(et(t6,v6)/et(s6,v6),0)} veces: la función crece rápido y tiene mucha curvatura, que el trapecio no capta.
""")

# ================================================================== INTERMEDIO
# 7. Chapra 21.2
f7 = lambda x: 1 - np.exp(-2 * x); v7 = exacta(f7, 0, 3, 3 + (np.exp(-6) - 1) / 2)
x74, y74 = valores(f7, 0, 3, 4); x73, y73 = valores(f7, 0, 3, 3); x75, y75 = valores(f7, 0, 3, 5)
s74 = simp13(y74, .75); s73 = simp38(y73, 1); s75, s75a, s75b = simp_mult(y75, .6)
ej("Chapra 21.2",
r"""
Evalúe la integral
\[
\int_0^3\left(1-e^{-2x}\right)dx
\]
a) en forma analítica; b) con la regla de Simpson 1/3 de aplicación múltiple, con $n=4$; c) con una sola aplicación de la regla de Simpson 3/8, y d) con la aplicación múltiple de las reglas de Simpson, con $n=5$ (1/3 en los dos primeros segmentos y 3/8 en los tres últimos). Determine el error relativo porcentual de cada estimación con base en el inciso a).
""", CH + "problema 21.2, p. 491 (incisos de Simpson).",
rf"""
a) $I=\Big[x+\dfrac{{e^{{-2x}}}}{{2}}\Big]_0^3=3+\dfrac{{e^{{-6}}-1}}{{2}}={num(v7,6)}$.

b) $h=0.75$: {fx(x74, y74)}.
\[
I=\frac{{0.75}}{{3}}\big[f(0)+4(f(0.75)+f(2.25))+2f(1.5)+f(3)\big]={num(s74,6)},\qquad \varepsilon_t={num(et(s74,v7),4)}~\%
\]
c) $h=1$: {fx(x73, y73)}.
\[
I=\frac{{3(1)}}{{8}}\big[f(0)+3f(1)+3f(2)+f(3)\big]={num(s73,6)},\qquad \varepsilon_t={num(et(s73,v7),4)}~\%
\]
d) $h=0.6$: {fx(x75, y75)}.
\[
I_{{1/3}}=\frac{{0.6}}{{3}}\big[f(0)+4f(0.6)+f(1.2)\big]={num(s75a,6)}
\]
\[
I_{{3/8}}=\frac{{3(0.6)}}{{8}}\big[f(1.2)+3f(1.8)+3f(2.4)+f(3)\big]={num(s75b,6)}
\]
$I={num(s75a,6)}+{num(s75b,6)}={num(s75,6)}$, \ $\varepsilon_t={num(et(s75,v7),4)}$~\%.
Los tres resultados tienen errores menores que 1~\%; el más exacto es el que usa más puntos.
""")

# 8. Chapra 21.4
f8 = lambda x: (x + 2 / x) ** 2; v8 = exacta(f8, 1, 2, (8 - 1) / 3 + 4 + 4 * (1 - .5))
r8 = [(n, trap(valores(f8, 1, 2, n)[1], 1 / n)) for n in (1, 2, 3, 4)]
ej("Chapra 21.4",
r"""
Integre la función siguiente en forma analítica y con la regla del trapecio, con $n=1$, 2, 3 y 4:
\[
\int_1^2\left(x+\frac{2}{x}\right)^2dx
\]
Use la solución analítica para calcular los errores relativos porcentuales verdaderos. ¿Cómo cambia el error cuando $n$ aumenta? ¿Es lo que predice la teoría?
""", CH + "problema 21.4, p. 491.",
rf"""
Analítica: $\left(x+\dfrac2x\right)^2=x^2+4+\dfrac{{4}}{{x^2}}$, así que
\[
I=\Big[\frac{{x^3}}{{3}}+4x-\frac4x\Big]_1^2=\frac73+4+2={num(v8,6)} .
\]
Trapecio con $h=1/n$:
\[
\begin{{array}}{{crrr}}
n & I_n & \varepsilon_t\ (\%) & E_t=I-I_n\\ \hline
""" + r"\\ ".join(f"{n} & {num(v,6)} & {num(et(v,v8),4)} & {num(v8-v,6)}" for n, v in r8) + rf"""
\end{{array}}
\]
El error es negativo (el trapecio sobrestima, porque la función es convexa: $f''>0$). La razón $E_1/E_2={num((v8-r8[0][1])/(v8-r8[1][1]),3)}$ y $E_2/E_4={num((v8-r8[1][1])/(v8-r8[3][1]),3)}$ son cercanas a 4: el error es proporcional a $h^2=1/n^2$, como predice $E_a=-\dfrac{{(b-a)^3}}{{12n^2}}\bar f''$.
""")

# 9. Chapra 21.5
f9 = lambda x: (4 * x - 3) ** 3; v9 = exacta(f9, -3, 5, ((4 * 5 - 3) ** 4 - (4 * -3 - 3) ** 4) / 16)
x94, y94 = valores(f9, -3, 5, 4); x95, y95 = valores(f9, -3, 5, 5)
s94 = simp13(y94, 2); s95, s95a, s95b = simp_mult(y95, 1.6)
ej("Chapra 21.5",
r"""
Integre la función siguiente en forma analítica y con las reglas de Simpson, con $n=4$ (Simpson 1/3) y $n=5$ (1/3 en los dos primeros segmentos y 3/8 en los tres últimos). Analice los resultados.
\[
\int_{-3}^{5}(4x-3)^3\,dx
\]
""", CH + "problema 21.5, p. 491.",
rf"""
Analítica: $I=\Big[\dfrac{{(4x-3)^4}}{{16}}\Big]_{{-3}}^{{5}}=\dfrac{{17^4-(-15)^4}}{{16}}=\dfrac{{83521-50625}}{{16}}={num(v9,6)}$.

$n=4$, $h=2$: {fx(x94, y94)}.
\[
I=\frac23\big[f(-3)+4(f(-1)+f(3))+2f(1)+f(5)\big]={num(s94,6)}
\]
$n=5$, $h=1.6$: {fx(x95, y95)}.
\[
I_{{1/3}}=\frac{{1.6}}{{3}}\big[f(-3)+4f(-1.4)+f(0.2)\big]={num(s95a,6)}
\]
\[
I_{{3/8}}=\frac{{3(1.6)}}{{8}}\big[f(0.2)+3f(1.8)+3f(3.4)+f(5)\big]={num(s95b,6)}
\]
$I={num(s95,6)}$.

Las dos estimaciones son \textbf{{exactas}} (salvo redondeo): el integrando es un polinomio cúbico y tanto Simpson 1/3 como Simpson 3/8 tienen error proporcional a $f^{{(4)}}$, que aquí es cero. Simpson 1/3 integra cúbicas exactamente aunque se construye con una parábola.
""")
assert abs(s94 - v9) < 1e-8 and abs(s95 - v9) < 1e-8

# 10. Chapra 21.13
x10 = np.array([0, .05, .15, .25, .35, .475, .6]); y10 = np.array([2, 1.8555, 1.5970, 1.3746, 1.1831, .9808, .8131])
f10 = lambda x: 2 * np.exp(-1.5 * x); v10 = exacta(f10, 0, .6, 4 / 3 * (1 - np.exp(-.9)))
assert np.allclose(f10(x10), y10, atol=6e-5)
t10 = trap_desigual(x10, y10); c10, p10 = desigual(x10, y10, True)
ej("Chapra 21.13",
r"""
La función $f(x)=2e^{-1.5x}$ se usó para generar la tabla siguiente de datos espaciados en forma desigual:
""" + datos(x10, y10) + r"""
Evalúe la integral de $a=0$ a $b=0.6$ con a) medios analíticos, b) la regla del trapecio y c) una combinación de las reglas del trapecio y de Simpson; emplee las reglas de Simpson siempre que sea posible para obtener la mayor exactitud. Para los incisos b) y c) calcule el error relativo porcentual verdadero.
""", CH + "problema 21.13, p. 492.",
rf"""
a) $I=\displaystyle\int_0^{{0.6}}2e^{{-1.5x}}dx=\frac{{4}}{{3}}\left(1-e^{{-0.9}}\right)={num(v10,6)}$.

b) Trapecio segmento por segmento, $I=\sum h_i\dfrac{{f(x_{{i-1}})+f(x_i)}}{{2}}$:
\[
I=0.05\,\frac{{2+1.8555}}{{2}}+0.1\,\frac{{1.8555+1.597}}{{2}}+\cdots+0.125\,\frac{{0.9808+0.8131}}{{2}}={num(t10,6)}
\]
$\varepsilon_t={num(et(t10,v10),3)}$~\%.
c) Anchos de los segmentos: $0.05,\ 0.1,\ 0.1,\ 0.1,\ 0.125,\ 0.125$. El primero es único (trapecio); los tres de $0.1$ admiten Simpson 3/8 y los dos de $0.125$, Simpson 1/3:
""" + tabla_partes(p10) + rf"""
$\varepsilon_t={num(et(c10,v10),3)}$~\%. La combinación reduce el error unas {num(et(t10,v10)/et(c10,v10),0)} veces; el error que queda proviene casi todo del primer segmento (trapecio) y del redondeo de la tabla a 4 decimales.
""")

# 11. Burden 4.4 7
f11 = lambda x: x ** 2 * np.log(x ** 2 + 1); v11 = quad(f11, 0, 2)[0]
x11, y11 = valores(f11, 0, 2, 8); t11 = trap(y11, .25); s11 = simp13(y11, .25)
ej("Burden 4.4 7",
r"""
Aproxime $\displaystyle\int_0^2x^2\ln(x^2+1)\,dx$ con $h=0.25$ usando a) la regla del trapecio de aplicación múltiple y b) la regla de Simpson 1/3 de aplicación múltiple. c) El valor de la integral con 7 cifras es $""" + num(v11, 7) + r"""$; calcule el error relativo porcentual de cada aproximación.
""", BU + "ejercicio 7 del conjunto 4.4, p. 210 (sin el inciso del punto medio).",
r"$n=(2-0)/0.25=8$ segmentos. Valores de la función:" + "\n" + datos(x11[:5], y11[:5], d=6) + "\n" + datos(x11[5:], y11[5:], d=6) + rf"""
a) $I=\dfrac{{0.25}}{{2}}\big[f(0)+2\sum_{{i=1}}^{{7}}f(x_i)+f(2)\big]=\boxed{{{num(t11,6)}}}$, \ $\varepsilon_t={num(et(t11,v11),4)}$~\%.

b) \[\begin{{aligned}}I&=\frac{{0.25}}{{3}}\big[f(0)+4(f(0.25)+f(0.75)+f(1.25)+f(1.75))\\&\qquad+2(f(0.5)+f(1)+f(1.5))+f(2)\big]=\boxed{{{num(s11,6)}}}\end{{aligned}}\]
$\varepsilon_t={num(et(s11,v11),4)}$~\%.

Con el mismo $h$, Simpson es unas {num(et(t11,v11)/et(s11,v11),0)} veces más exacta. (La suma de los valores interiores es ${num(y11[1:-1].sum(),6)}$; la de los impares, ${num(y11[1:-1:2].sum(),6)}$; la de los pares, ${num(y11[2:-1:2].sum(),6)}$.)
""")

# 12. Chapra 21.12
f12 = lambda x: -46 + 45 * x - 14 * x ** 2 + 2 * x ** 3 - .075 * x ** 4
F12 = lambda x: -46 * x + 22.5 * x ** 2 - 14 / 3 * x ** 3 + .5 * x ** 4 - .015 * x ** 5
v12 = exacta(f12, 2, 10, F12(10) - F12(2)); m12 = v12 / 8
x12, y12 = valores(f12, 2, 10, 5); s12, s12a, s12b = simp_mult(y12, 1.6)
ej("Chapra 21.12",
r"""
Determine el valor medio de la función
\[
f(x)=-46+45x-14x^2+2x^3-0.075x^4
\]
entre $x=2$ y $x=10$, a) con la definición $\bar f=\dfrac{1}{b-a}\displaystyle\int_a^bf(x)\,dx$ y la evaluación analítica de la integral, y b) con la misma definición y una versión de cinco segmentos de las reglas de Simpson (1/3 en los dos primeros y 3/8 en los tres últimos). Calcule el error relativo porcentual de b).
""", CH + "problema 21.12, p. 492 (sin el inciso de la gráfica).",
rf"""
a) $F(x)=-46x+22.5x^2-\dfrac{{14}}{{3}}x^3+0.5x^4-0.015x^5$; \ $\displaystyle\int_2^{{10}}f\,dx=F(10)-F(2)={num(v12,6)}$, \ $\bar f=\dfrac{{{num(v12,6)}}}{{8}}=\boxed{{{num(m12,6)}}}$.

b) $h=8/5=1.6$: {fx(x12, y12)}.
\[
I_{{1/3}}=\frac{{1.6}}{{3}}\big[f(2)+4f(3.6)+f(5.2)\big]={num(s12a,6)}
\]
\[
I_{{3/8}}=\frac{{3(1.6)}}{{8}}\big[f(5.2)+3f(6.8)+3f(8.4)+f(10)\big]={num(s12b,6)}
\]
$I={num(s12,6)}$, \ $\bar f={num(s12/8,6)}$, \ $\varepsilon_t={num(et(s12,v12),4)}$~\%. El error es pequeño pero no nulo, porque la función es de grado 4 y Simpson es exacta solo hasta grado 3.
""")

# ================================================================== AVANZADO
# 13. Burden 4.4 11a,b
f13 = lambda x: np.exp(2 * x) * np.sin(3 * x); v13 = exacta(f13, 0, 2, (np.exp(4) * (2 * np.sin(6) - 3 * np.cos(6)) + 3) / 13)
xg = np.linspace(0, 2, 200001)
d2 = np.exp(2 * xg) * (-5 * np.sin(3 * xg) + 12 * np.cos(3 * xg)); d4 = np.exp(2 * xg) * (-119 * np.sin(3 * xg) - 120 * np.cos(3 * xg))
M2, M4 = np.abs(d2).max(), np.abs(d4).max()
# comprobación de las derivadas con diferencias finitas
assert abs(seg_centrada4(f13, 1.3, 1e-3) - np.interp(1.3, xg, d2)) < 1e-3 * M2
hT = math.sqrt(12e-4 / (2 * M2)); nT = math.ceil(2 / hT); hS = (180e-4 / (2 * M4)) ** .25; nS = math.ceil(2 / hS); nS += nS % 2
IT = trap(valores(f13, 0, 2, nT)[1], 2 / nT); IS = simp13(valores(f13, 0, 2, nS)[1], 2 / nS)
assert abs(IT - v13) < 1e-4 and abs(IS - v13) < 1e-4
ej("Burden 4.4 11ab",
r"""
Determine los valores de $n$ y $h$ necesarios para aproximar
\[
\int_0^2e^{2x}\sin 3x\,dx
\]
con un error menor que $10^{-4}$, usando a) la regla del trapecio de aplicación múltiple y b) la regla de Simpson 1/3 de aplicación múltiple. Use las cotas $|E_T|\le\dfrac{(b-a)h^2}{12}\max|f''|$ y $|E_S|\le\dfrac{(b-a)h^4}{180}\max|f^{(4)}|$. Puede usar Python para hallar los máximos y para comprobar que las aproximaciones cumplen la tolerancia.
""", BU + "ejercicio 11 del conjunto 4.4, pp. 210 (sin el inciso del punto medio).",
rf"""
Derivadas:
\[f''(x)=e^{{2x}}(12\cos3x-5\sin3x),\qquad f^{{(4)}}(x)=-e^{{2x}}(120\cos3x+119\sin3x).\] Evaluándolas en una malla fina de $[0,2]$: $\max|f''|\approx{num(M2,2)}$ y $\max|f^{{(4)}}|\approx{num(M4,1)}$ (los dos cerca de $x=2$, donde $e^{{2x}}$ es mayor).

a) $\dfrac{{2h^2}}{{12}}({num(M2,2)})<10^{{-4}}\Rightarrow h<{num(hT,6)}$, así que $n=2/h>{num(2/hT,1)}$: $\boxed{{n={nT}}}$, $h={num(2/nT,6)}$.

b) $\dfrac{{2h^4}}{{180}}({num(M4,1)})<10^{{-4}}\Rightarrow h<{num(hS,5)}$, $n>{num(2/hS,2)}$ y $n$ debe ser par: $\boxed{{n={nS}}}$, $h={num(2/nS,6)}$.

Comprobación: el valor exacto es $\dfrac{{e^4(2\sin6-3\cos6)+3}}{{13}}={num(v13,7)}$; con esos $n$, el trapecio da ${num(IT,7)}$ (error ${sig(abs(IT-v13),2)}$) y Simpson da ${num(IS,7)}$ (error ${sig(abs(IS-v13),2)}$). Las cotas son conservadoras, pero garantizan la tolerancia; Simpson necesita unas {num(nT/nS,0)} veces menos segmentos.
""")

# 14. Burden 4.3 18 (y grado de precisión)
A14 = np.array([[1, 1, 1], [0, 1, 2], [0, 1, 4.]]); b14 = np.array([2, 2, 8 / 3]); c14 = np.linalg.solve(A14, b14)
assert np.allclose(c14, [1 / 3, 4 / 3, 1 / 3])
ej("Burden 4.3 18",
r"""
La fórmula de cuadratura
\[
\int_0^2f(x)\,dx\approx c_0f(0)+c_1f(1)+c_2f(2)
\]
es exacta para todos los polinomios de grado menor o igual que 2.

a) Determine $c_0$, $c_1$ y $c_2$. ¿Qué regla conocida se obtiene?

b) Determine el grado de precisión de la fórmula, es decir, el mayor grado $m$ tal que la fórmula es exacta para todo polinomio de grado $\le m$.
""", BU + "ejercicio 18 del conjunto 4.3, p. 202.",
r"""
a) Se exige exactitud para $f=1$, $x$, $x^2$:
\[
\begin{aligned}
f=1:&\quad c_0+c_1+c_2=\int_0^2dx=2\\
f=x:&\quad c_1+2c_2=\int_0^2x\,dx=2\\
f=x^2:&\quad c_1+4c_2=\int_0^2x^2dx=\tfrac83
\end{aligned}
\]
Restando las dos últimas: $2c_2=\tfrac23\Rightarrow c_2=\tfrac13$; luego $c_1=\tfrac43$ y $c_0=\tfrac13$:
\[
\int_0^2f(x)\,dx\approx\frac13\big[f(0)+4f(1)+f(2)\big],
\]
que es la regla de Simpson 1/3 con $h=1$.

b) Con $f=x^3$: la fórmula da $\tfrac13(0+4+8)=4$ y la integral es $\tfrac{2^4}{4}=4$: también es exacta. Con $f=x^4$: la fórmula da $\tfrac13(0+4+16)=\tfrac{20}{3}\approx6.667$ y la integral es $\tfrac{32}{5}=6.4$: no es exacta. El grado de precisión es $\boxed{3}$, uno más de lo que se exigió, por la simetría de los nodos. Por eso el error de Simpson 1/3 depende de $f^{(4)}$.
""")

# 15. Burden 4.3 16
pruebas = [(k, 9 / 4 * 1 ** k + 3 / 4 * 3 ** k, 3 ** (k + 1) / (k + 1)) for k in range(4)]
assert [abs(p - q) < 1e-12 for _, p, q in pruebas] == [True, True, True, False]
ej("Burden 4.3 16",
r"""
Sea $h=(b-a)/3$, $x_0=a$, $x_1=a+h$ y $x_2=b$. Encuentre el grado de precisión de la fórmula de cuadratura
\[
\int_a^bf(x)\,dx\approx\frac94hf(x_1)+\frac34hf(x_2).
\]
Sugerencia: como el grado de precisión no cambia con una traslación y un cambio de escala, puede tomar $a=0$, $b=3$ ($h=1$).
""", BU + "ejercicio 16 del conjunto 4.3, p. 202.",
r"""
Con $a=0$, $b=3$, $h=1$: la fórmula es $Q(f)=\tfrac94f(1)+\tfrac34f(3)$.
\[
\begin{array}{cccc}
f & \int_0^3f\,dx & Q(f) & \text{¿Exacta?}\\ \hline
""" + r"\\ ".join(f"x^{k}" .replace("x^0", "1").replace("x^1", "x") + f" & {num(q,4)} & {num(p,4)} & " + (r"\text{sí}" if abs(p - q) < 1e-12 else r"\text{no}") for k, p, q in pruebas) + r"""
\end{array}
\]
La fórmula es exacta para $1$, $x$ y $x^2$ (y, por linealidad, para todo polinomio de grado $\le2$), pero no para $x^3$. Su grado de precisión es $\boxed{2}$. Con solo dos evaluaciones logra el mismo grado que una parábola de interpolación, porque los nodos y los pesos se eligieron juntos.
""")

# 16. Chapra 21.9
g, m, cd = 9.81, 68.1, .25
v16 = lambda t: np.sqrt(g * m / cd) * np.tanh(np.sqrt(g * cd / m) * t)
d16 = exacta(v16, 0, 10, m / cd * np.log(np.cosh(np.sqrt(g * cd / m) * 10)))
r16 = [(n, trap(valores(v16, 0, 10, n)[1], 10 / n)) for n in (1, 2, 4, 8, 16, 32)]
n3 = next(n for n, I in r16 if et(I, d16) < .05)
ej("Chapra 21.9",
r"""
Si la fuerza de resistencia del aire sobre un objeto que cae es proporcional al cuadrado de la velocidad, la velocidad es
\[
v(t)=\sqrt{\frac{gm}{c_d}}\tanh\left(\sqrt{\frac{gc_d}{m}}\,t\right),
\]
donde $c_d$ es el coeficiente de arrastre de segundo orden. Con $g=9.81$ m/s$^2$, $m=68.1$ kg y $c_d=0.25$ kg/m:

a) Use integración analítica para determinar qué distancia cae el objeto en 10 s. (Sugerencia: $\int\tanh(ku)\,du=\frac1k\ln\cosh(ku)$.)

b) Haga lo mismo con la regla del trapecio de aplicación múltiple. Use un $n$ suficientemente grande para obtener tres cifras significativas de exactitud.
""", CH + "problema 21.9, p. 492.",
rf"""
a) Con $k=\sqrt{{gc_d/m}}={num(np.sqrt(g*cd/m),6)}$ s$^{{-1}}$ y $\sqrt{{gm/c_d}}={num(np.sqrt(g*m/cd),5)}$ m/s:
\[
d=\int_0^{{10}}v\,dt=\sqrt{{\frac{{gm}}{{c_d}}}}\frac1k\ln\cosh(10k)=\frac{{m}}{{c_d}}\ln\cosh(10k)={num(d16,4)}\ \text{{m}}.
\]
b) Trapecio con $n$ creciente:
\[
\begin{{array}}{{rrr}}
n & d_n\ (\text{{m}}) & \varepsilon_t\ (\%)\\ \hline
""" + r"\\ ".join(f"{n} & {num(I,4)} & {num(et(I,d16),4)}" for n, I in r16) + rf"""
\end{{array}}
\]
Tres cifras significativas exigen $\varepsilon_t<0.5\times10^{{2-3}}$~\%, es decir, menos de 0.05~\%, lo que se logra desde $\boxed{{n={n3}}}$. La función es cóncava ($v''<0$), así que el trapecio subestima la distancia.
""")

# 17. Burden 4.4 15
def f17(x):
    if x <= .1: return x ** 3 + 1
    if x <= .2: return 1.001 + .03 * (x - .1) + .3 * (x - .1) ** 2 + 2 * (x - .1) ** 3
    return 1.009 + .15 * (x - .2) + .9 * (x - .2) ** 2 + 2 * (x - .2) ** 3
v17 = quad(f17, 0, .1)[0] + quad(f17, .1, .2)[0] + quad(f17, .2, .3)[0]
v17a = (.1 ** 4 / 4 + .1) + (1.001 * .1 + .03 * .1 ** 2 / 2 + .3 * .1 ** 3 / 3 + 2 * .1 ** 4 / 4) + (1.009 * .1 + .15 * .1 ** 2 / 2 + .9 * .1 ** 3 / 3 + 2 * .1 ** 4 / 4)
assert abs(v17 - v17a) < 1e-13
x17, y17 = valores(f17, 0, .3, 6); t17 = trap(y17, .05); s17 = simp13(y17, .05); cota17 = .3 * .05 ** 2 / 12 * 3.0
ej("Burden 4.4 15",
r"""
Sea $f$ definida por
\[
f(x)=\begin{cases}x^3+1, & 0\le x\le0.1,\\ 1.001+0.03(x-0.1)+0.3(x-0.1)^2+2(x-0.1)^3, & 0.1\le x\le0.2,\\ 1.009+0.15(x-0.2)+0.9(x-0.2)^2+2(x-0.2)^3, & 0.2\le x\le0.3.\end{cases}
\]
a) Investigue la continuidad de $f$ y de sus derivadas en $x=0.1$ y $x=0.2$.

b) Use la regla del trapecio de aplicación múltiple con $n=6$ para aproximar $\int_0^{0.3}f(x)\,dx$ y estime el error con la cota del error.

c) Use la regla de Simpson 1/3 de aplicación múltiple con $n=6$. ¿Es más exacta que en b)? Explique.
""", BU + "ejercicio 15 del conjunto 4.4, p. 211.",
rf"""
a) En $x=0.1$: los dos tramos valen $1.001$; $f'=3x^2=0.03$ y $0.03$; $f''=6x=0.6$ y $2(0.3)=0.6$; $f'''=6$ y $12$. En $x=0.2$: el segundo tramo vale $1.001+0.003+0.003+0.002=1.009$, $f'=0.03+0.06+0.06=0.15$, $f''=0.6+1.2=1.8=2(0.9)$ y $f'''=12=12$. Por tanto $f$, $f'$ y $f''$ son continuas en $[0,0.3]$ y $f'''$ es discontinua en $x=0.1$.

b) $h=0.05$: {fx(x17, y17, 8)}.
\[
I_T=\frac{{0.05}}{{2}}\big[f(0)+2\sum f(x_i)+f(0.3)\big]={num(t17,8)}
\]
Cota: $f''$ crece hasta $f''(0.3)=1.8+12(0.1)=3$, así que $|E|\le\dfrac{{0.3(0.05)^2}}{{12}}(3)={num(cota17,8)}$. El valor exacto (integrando cada cúbica) es ${num(v17,8)}$ y el error real es ${num(abs(v17-t17),8)}$, menor que la cota.

c) $I_S=\dfrac{{0.05}}{{3}}\big[f(0)+4(f(0.05)+f(0.15)+f(0.25))+2(f(0.1)+f(0.2))+f(0.3)\big]={num(s17,8)}$: es \textbf{{exacta}} (error ${sig(abs(s17-v17),1)}$, solo redondeo). Cada par de segmentos de Simpson cae dentro de un solo tramo, y en cada tramo $f$ es una cúbica, que Simpson 1/3 integra sin error. La discontinuidad de $f'''$ no afecta porque está justo en un nodo que separa pares.
""")
assert abs(s17 - v17) < 1e-12

# ================================================================== CÓDIGO
os.makedirs(CARPETA, exist_ok=True)
def programa(nombre, texto):
    with open(f"{CARPETA}/{nombre}", "w") as f:
        f.write(texto.lstrip())
    return ejecutar(CARPETA, nombre)

POLI = r"f(x)=0.2+25x-200x^2+675x^3-900x^4+400x^5"
out = programa("U5-trapecio.py", r'''
# Regla del trapecio de aplicación múltiple
# (Chapra, fig. 21.9; problema 21.16)
import numpy as np


def trapecio(f, a, b, n):
    """Integral de f en [a, b] con n segmentos iguales."""
    if n < 1:
        raise ValueError("n debe ser al menos 1")
    h = (b - a) / n
    x = np.linspace(a, b, n + 1)
    y = f(x)
    return h / 2 * (y[0] + 2 * np.sum(y[1:-1]) + y[-1])


f = lambda x: 0.2 + 25*x - 200*x**2 + 675*x**3 - 900*x**4 + 400*x**5
exacta = 1.640533          # valor analítico de la integral de 0 a 0.8
print(" n        I        Et       et (%)")
anterior = None
for n in [1, 2, 4, 8, 16, 32, 64]:
    I = trapecio(f, 0, 0.8, n)
    Et = exacta - I
    razon = ""
    if anterior is not None:
        razon = f"   Et(n/2)/Et(n) = {anterior / Et:5.2f}"
    print(f"{n:3d}  {I:9.6f}  {Et:9.6f}  {abs(Et) / exacta * 100:8.4f}{razon}")
    anterior = Et
# Comprobación con NumPy
x = np.linspace(0, 0.8, 65)
print("np.trapezoid con n = 64:", round(float(np.trapezoid(f(x), x)), 6))
''')
assert "1.068800" in out
ej("Chapra 21.16",
r"""
Escriba en Python una función \texttt{trapecio(f, a, b, n)} que aplique la regla del trapecio de aplicación múltiple con $n$ segmentos iguales. Pruébela con la integral de
\[
""" + POLI + r"""
\]
de $a=0$ a $b=0.8$, cuyo valor exacto es $1.640533$: para $n=2$ debe obtener $1.0688$. Luego calcule la integral con $n=1,2,4,\dots,64$, muestre el error verdadero en cada caso y verifique que el error se divide aproximadamente entre 4 cada vez que $n$ se duplica.
""", CH + "problema 21.16, p. 492 (prueba con el ejemplo 21.2, p. 474).",
codigo("U5-trapecio.py") + salida("U5-trapecio.py") + r"""
La razón entre errores consecutivos tiende a 4: al duplicar $n$, $h$ se reduce a la mitad y el error, que es $O(h^2)$, se divide entre 4. Para $n=1$ y $n=2$ la razón todavía no es 4 porque $h$ es grande y el término $O(h^2)$ no domina.
""")

out = programa("U5-simpson.py", r'''
# Reglas de Simpson de aplicación múltiple
# (Chapra, fig. 21.13c; problema 21.17)
# Si n es par usa solo 1/3; si n es impar usa 1/3 en los primeros n-3 segmentos
# y 3/8 en los tres últimos.
import numpy as np
from scipy.integrate import simpson


def simpson13(y, h):
    """Simpson 1/3 sobre los valores y (número par de segmentos)."""
    return h / 3 * (y[0] + 4 * np.sum(y[1:-1:2])
                    + 2 * np.sum(y[2:-1:2]) + y[-1])


def simpson38(y, h):
    """Simpson 3/8 sobre cuatro valores (tres segmentos)."""
    return 3 * h / 8 * (y[0] + 3 * y[1] + 3 * y[2] + y[3])


def simpson_multiple(f, a, b, n):
    if n < 2:
        raise ValueError("Simpson necesita al menos 2 segmentos")
    h = (b - a) / n
    y = f(np.linspace(a, b, n + 1))
    if n % 2 == 0:
        return simpson13(y, h)
    if n == 3:
        return simpson38(y, h)
    return simpson13(y[:n - 2], h) + simpson38(y[n - 3:], h)


f = lambda x: 0.2 + 25*x - 200*x**2 + 675*x**3 - 900*x**4 + 400*x**5
exacta = 1.640533
print(" n        I        et (%)")
for n in range(2, 11):
    I = simpson_multiple(f, 0, 0.8, n)
    print(f"{n:3d}  {I:9.6f}  {abs(exacta - I) / exacta * 100:8.4f}")
x = np.linspace(0, 0.8, 5)
print("scipy simpson con n = 4:", round(float(simpson(f(x), x=x)), 6))
''')
assert "1.623467" in out
ej("Chapra 21.17",
r"""
Escriba en Python una función \texttt{simpson\_multiple(f, a, b, n)} que use la regla de Simpson 1/3 de aplicación múltiple cuando $n$ es par y, cuando $n$ es impar, Simpson 1/3 en los primeros $n-3$ segmentos y Simpson 3/8 en los tres últimos. Pruébela con la integral de
\[
""" + POLI + r"""
\]
de 0 a 0.8 (valor exacto $1.640533$): con $n=4$ debe obtener $1.623467$. Muestre los resultados para $n=2,\dots,10$ y compare el caso $n=4$ con \texttt{scipy.integrate.simpson}.
""", CH + "problema 21.17, p. 492 (prueba con el ejemplo 21.5, p. 480).",
codigo("U5-simpson.py") + salida("U5-simpson.py") + r"""
Con $n$ par el error baja rápidamente ($O(h^4)$). Con $n$ impar el resultado es comparable al de los pares vecinos, gracias a que la regla 3/8 tiene el mismo orden de error que la 1/3. \texttt{scipy.integrate.simpson} coincide con la función propia para $n$ par.
""")

x21 = [0, .12, .22, .32, .36, .40, .44, .54, .64, .70, .80]
y21 = [.2, 1.309729, 1.305241, 1.743393, 2.074903, 2.456, 2.842985, 3.507297, 3.181929, 2.363, .232]
fpol = lambda x: .2 + 25 * x - 200 * x ** 2 + 675 * x ** 3 - 900 * x ** 4 + 400 * x ** 5
assert np.allclose(fpol(np.array(x21)), y21, atol=1e-6)
out = programa("U5-datos-desiguales.py", r'''
# Integración de datos con espaciamiento desigual
# (Chapra, fig. 21.15b; problema 21.18)
# En cada grupo de segmentos consecutivos de igual ancho:
#   1 segmento -> trapecio
#   número impar (>= 3) -> un Simpson 3/8 y el resto con Simpson 1/3
#   número par -> Simpson 1/3
import numpy as np


def integrar_desigual(x, y, tol=1e-9):
    x = np.asarray(x, float); y = np.asarray(y, float)
    h = np.diff(x); n = len(h)
    total = 0.0; i = 0
    while i < n:
        k = 1                    # cuántos segmentos iguales siguen
        while i + k < n and abs(h[i + k] - h[i]) < tol:
            k += 1
        if k == 1:
            parte, regla, usados = h[i] * (y[i] + y[i + 1]) / 2, "trapecio", 1
        elif k % 2 == 1:
            parte = 3 * h[i] / 8 * (y[i] + 3 * y[i + 1]
                                    + 3 * y[i + 2] + y[i + 3])
            regla, usados = "Simpson 3/8", 3
        else:
            parte = h[i] / 3 * (y[i] + 4 * y[i + 1] + y[i + 2])
            regla, usados = "Simpson 1/3", 2
        print(f"  [{x[i]:.2f}, {x[i + usados]:.2f}]  {regla:12s} {parte:.7f}")
        total += parte
        i += usados
    return total


x = [0, 0.12, 0.22, 0.32, 0.36, 0.40, 0.44, 0.54, 0.64, 0.70, 0.80]
y = [0.2, 1.309729, 1.305241, 1.743393, 2.074903, 2.456,
     2.842985, 3.507297, 3.181929, 2.363, 0.232]
exacta = 1.640533
I = integrar_desigual(x, y)
It = np.trapezoid(y, x)
et = lambda v: abs(exacta - v) / exacta * 100
print(f"Combinación:   I = {I:.6f}  (et = {et(I):.2f} %)")
print(f"Solo trapecio: I = {It:.6f}  (et = {et(It):.2f} %)")
''')
I21 = desigual(x21, y21); assert f"{I21:.6f}" in out
ej("Chapra 21.18",
r"""
Escriba en Python una función que integre datos con espaciamiento desigual: en cada grupo de segmentos consecutivos de igual ancho debe usar Simpson 3/8 o Simpson 1/3 cuando sea posible, y el trapecio en los segmentos aislados. Pruébela con los datos siguientes, generados con $""" + POLI + r"""$ (integral exacta de 0 a 0.8: $1.640533$):
\[
\begin{array}{c|cccccc}
x & 0 & 0.12 & 0.22 & 0.32 & 0.36 & 0.40\\ \hline
f(x) & 0.2 & 1.309729 & 1.305241 & 1.743393 & 2.074903 & 2.456
\end{array}
\]
\[
\begin{array}{c|ccccc}
x & 0.44 & 0.54 & 0.64 & 0.70 & 0.80\\ \hline
f(x) & 2.842985 & 3.507297 & 3.181929 & 2.363 & 0.232
\end{array}
\]
Compare con el resultado de usar solo el trapecio.
""", CH + "problema 21.18, p. 492 (datos de la tabla 21.3 y ejemplo 21.8, pp. 487--488).",
codigo("U5-datos-desiguales.py") + salida("U5-datos-desiguales.py") + r"""
Los anchos son $0.12$; $0.10,0.10$; $0.04,0.04,0.04$; $0.10,0.10$; $0.06$; $0.10$. La combinación aprovecha los grupos de anchos iguales y reduce el error a menos de la mitad del que deja el trapecio solo. Observe que el programa compara anchos con una tolerancia: con números de punto flotante, $0.22-0.12$ y $0.32-0.22$ no son exactamente iguales.
""")

out = programa("U5-normal.py", r'''
# Probabilidad de la distribución normal con Simpson 1/3 y n creciente
# (Burden, ejercicio 20 del conjunto 4.4)
import math
import numpy as np


def simpson13(f, a, b, n):
    h = (b - a) / n
    y = f(np.linspace(a, b, n + 1))
    return h / 3 * (y[0] + 4 * np.sum(y[1:-1:2])
                    + 2 * np.sum(y[2:-1:2]) + y[-1])


def normal(x, sigma=1.0):
    return np.exp(-0.5 * (x / sigma) ** 2) / (sigma * np.sqrt(2 * np.pi))


tol = 1e-5
for k in [1, 2, 3]:                       # intervalos [-k sigma, k sigma]
    n = 2
    I_ant = simpson13(normal, -k, k, n)
    while True:          # duplica n hasta que dos valores difieran < tol
        n *= 2
        I = simpson13(normal, -k, k, n)
        if abs(I - I_ant) < tol:
            break
        I_ant = I
    exacta = math.erf(k / math.sqrt(2))
    print(f"[-{k}s, {k}s]: n = {n:3d}  I = {I:.6f}  exacta = {exacta:.6f}"
          f"  error = {abs(I - exacta):.1e}")
''')
ej("Burden 4.4 20",
r"""
La función de densidad normal con media 0 y desviación estándar $\sigma$ es
\[
f(x)=\frac{1}{\sigma\sqrt{2\pi}}e^{-\frac12(x/\sigma)^2}.
\]
La probabilidad de que un valor de esa distribución esté en $[a,b]$ es $\int_a^bf(x)\,dx$. Escriba un programa en Python que aproxime, con error menor que $10^{-5}$, la probabilidad de que el valor esté en a) $[-\sigma,\sigma]$, b) $[-2\sigma,2\sigma]$ y c) $[-3\sigma,3\sigma]$. Use la regla de Simpson 1/3 de aplicación múltiple duplicando $n$ hasta que dos resultados consecutivos difieran en menos de $10^{-5}$. Compare con el valor exacto $\operatorname{erf}(k/\sqrt2)$ que da \texttt{math.erf}. (El resultado no depende de $\sigma$; puede usar $\sigma=1$.)
""", BU + "ejercicio 20 del conjunto 4.4, p. 211.",
codigo("U5-normal.py") + salida("U5-normal.py") + r"""
Se obtienen las probabilidades conocidas 68.27~\%, 95.45~\% y 99.73~\%. El criterio de parada compara dos aproximaciones sucesivas (error aproximado); el error verdadero resulta aún menor, porque al duplicar $n$ el error de Simpson se divide entre unas 16.
""")

out = programa("U5-elipse.py", r'''
# Longitud de la elipse 4x^2 + 9y^2 = 36
# (Burden, ejercicio 21 del conjunto 4.4)
# Parametrización: x = 3 cos t, y = 2 sin t, 0 <= t <= 2 pi
# L = integral de sqrt(x'(t)^2 + y'(t)^2)
#   = integral de sqrt(9 sin^2 t + 4 cos^2 t)
import numpy as np
from scipy.integrate import quad


def simpson13(f, a, b, n):
    h = (b - a) / n
    y = f(np.linspace(a, b, n + 1))
    return h / 3 * (y[0] + 4 * np.sum(y[1:-1:2])
                    + 2 * np.sum(y[2:-1:2]) + y[-1])


rapidez = lambda t: np.sqrt(9 * np.sin(t)**2 + 4 * np.cos(t)**2)
n, tol = 2, 1e-6
# por simetría: 4 veces el primer cuadrante
L_ant = 4 * simpson13(rapidez, 0, np.pi / 2, n)
print("  n        L")
while True:
    n *= 2
    L = 4 * simpson13(rapidez, 0, np.pi / 2, n)
    print(f"{n:3d}  {L:.8f}")
    if abs(L - L_ant) < tol:
        break
    L_ant = L
print(f"Longitud = {L:.6f}")
print(f"quad     = {quad(rapidez, 0, 2 * np.pi)[0]:.6f}")
''')
Lq = quad(lambda t: np.sqrt(9 * np.sin(t) ** 2 + 4 * np.cos(t) ** 2), 0, 2 * np.pi)[0]
assert f"{Lq:.6f}" in out.splitlines()[-2]
ej("Burden 4.4 21",
r"""
Escriba un programa en Python que determine, con error menor que $10^{-6}$, la longitud de la elipse $4x^2+9y^2=36$. Use la parametrización $x=3\cos t$, $y=2\sin t$, la fórmula de longitud de arco
\[
L=\int_0^{2\pi}\sqrt{x'(t)^2+y'(t)^2}\,dt
\]
y la regla de Simpson 1/3 de aplicación múltiple, duplicando $n$ hasta que dos resultados consecutivos difieran en menos de $10^{-6}$. Aproveche la simetría de la elipse. Compare con \texttt{scipy.integrate.quad}.
""", BU + "ejercicio 21 del conjunto 4.4, p. 211.",
codigo("U5-elipse.py") + salida("U5-elipse.py") + rf"""
$x'=-3\sin t$ y $y'=2\cos t$, así que el integrando es $\sqrt{{9\sin^2t+4\cos^2t}}$. Por simetría basta integrar en $[0,\pi/2]$ y multiplicar por 4. La longitud es $L\approx\boxed{{{num(Lq,6)}}}$. Esta integral (elíptica) no tiene primitiva elemental: es un caso típico en el que la integración numérica es la única opción práctica. Simpson converge muy rápido porque el integrando es suave y periódico.
""")

# ================================================================== APLICACIÓN
# 23. Chapra 21.19
y23 = np.array([0, 1, 3, 5, 7, 8, 9, 10.]); H23 = np.array([0, 1, 1.5, 3, 3.5, 3.2, 2, 0]); U23 = np.array([0, .1, .12, .2, .25, .3, .15, 0])
A23, pA = desigual(y23, H23, True); Q23, pQ = desigual(y23, H23 * U23, True)
At23 = trap_desigual(y23, H23); Qt23 = trap_desigual(y23, H23 * U23)
ej("Chapra 21.19",
r"""
Se recolectaron los datos siguientes de una sección transversal de un río ($y$ = distancia desde una orilla, $H$ = profundidad y $U$ = velocidad):
\[
\begin{array}{c|cccccccc}
y\ (\mathrm{m}) & 0 & 1 & 3 & 5 & 7 & 8 & 9 & 10\\ \hline
H\ (\mathrm{m}) & 0 & 1 & 1.5 & 3 & 3.5 & 3.2 & 2 & 0\\
U\ (\mathrm{m/s}) & 0 & 0.1 & 0.12 & 0.2 & 0.25 & 0.3 & 0.15 & 0
\end{array}
\]
Use integración numérica (trapecio y Simpson donde sea posible) para calcular a) el área de la sección transversal, $A_c=\int_0^{10}H(y)\,dy$; b) la profundidad promedio; c) el caudal, $Q=\int_0^{10}H(y)U(y)\,dy$, y d) la velocidad promedio, $\bar U=Q/A_c$.
""", CH + "problema 21.19, p. 492.",
r"""
Anchos de los segmentos: $1,\ 2,\ 2,\ 2,\ 1,\ 1,\ 1$. Se usa trapecio en $[0,1]$, Simpson 3/8 en $[1,7]$ (tres segmentos de 2 m) y Simpson 3/8 en $[7,10]$ (tres de 1 m).

a) Área:
""" + tabla_partes(pA, 4) + rf"""
$A_c\approx\boxed{{{num(A23,3)}\ \mathrm{{m^2}}}}$ (solo con trapecio: ${num(At23,3)}$ m$^2$).

b) Profundidad promedio: $\bar H=A_c/10={num(A23/10,3)}$ m.

c) Producto $HU$ (m$^2$/s): ${', '.join(num(v,4) for v in H23*U23)}$.
""" + tabla_partes(pQ, 5) + rf"""
$Q\approx\boxed{{{num(Q23,3)}\ \mathrm{{m^3/s}}}}$ (solo con trapecio: ${num(Qt23,3)}$ m$^3$/s).

d) $\bar U=Q/A_c={num(Q23,4)}/{num(A23,4)}=\boxed{{{num(Q23/A23,4)}\ \mathrm{{m/s}}}}$.

Como los datos son escasos, las dos reglas difieren en algunos porcentajes; las estimaciones son razonables para un aforo de campo.
""")

# 24. Chapra 21.22
p24 = np.array([336, 294.4, 266.4, 260.8, 260.5, 249.6, 193.6, 165.6]); V24 = np.array([.5, 2, 3, 4, 6, 8, 10, 11])
W24, pW = desigual(V24, p24, True); Wt24 = trap_desigual(V24, p24)
ej("Chapra 21.22",
r"""
El trabajo producido por un proceso termodinámico se calcula con $W=\int p\,dV$, donde $p$ es la presión y $V$ el volumen. Con una combinación de las reglas del trapecio, de Simpson 1/3 y de Simpson 3/8, use los datos siguientes para calcular el trabajo en kJ (1 kJ = 1 kN$\cdot$m):
\[
\begin{array}{c|cccccccc}
p\ (\mathrm{kPa}) & 336 & 294.4 & 266.4 & 260.8 & 260.5 & 249.6 & 193.6 & 165.6\\ \hline
V\ (\mathrm{m^3}) & 0.5 & 2 & 3 & 4 & 6 & 8 & 10 & 11
\end{array}
\]
""", CH + "problema 21.22, p. 493.",
r"""
Anchos: $1.5;\ 1,\ 1;\ 2,\ 2,\ 2;\ 1$. Trapecio en el primero y en el último, Simpson 1/3 en $[2,4]$ y Simpson 3/8 en $[4,10]$:
""" + tabla_partes(pW, 3) + rf"""
Como kPa$\cdot$m$^3$ = kN/m$^2\cdot$m$^3$ = kN$\cdot$m = kJ: $W\approx\boxed{{{num(W24,1)}\ \text{{kJ}}}}$. Con solo el trapecio se obtendría ${num(Wt24,1)}$ kJ; la diferencia es menor que 0.5~\%, porque los datos son bastante suaves.
""")

# 25. Chapra 24.5
t25 = np.array([0, 10, 20, 30, 35, 40, 45, 50.]); Q25 = np.array([4, 4.8, 5.2, 5, 4.6, 4.3, 4.3, 5]); c25 = np.array([10, 35, 55, 52, 40, 37, 32, 34.])
M25, pM = desigual(t25, Q25 * c25, True); Mt25 = trap_desigual(t25, Q25 * c25)
ej("Chapra 24.5",
r"""
La masa que sale de un reactor entre $t_1$ y $t_2$ es $M=\int_{t_1}^{t_2}Q(t)c(t)\,dt$, donde $Q$ es el caudal y $c$ la concentración. Use integración numérica (la mejor combinación de trapecio y Simpson) para calcular cuánta masa sale del reactor según las mediciones siguientes:
\[
\begin{array}{c|cccccccc}
t\ (\mathrm{min}) & 0 & 10 & 20 & 30 & 35 & 40 & 45 & 50\\ \hline
Q\ (\mathrm{m^3/min}) & 4 & 4.8 & 5.2 & 5.0 & 4.6 & 4.3 & 4.3 & 5.0\\
c\ (\mathrm{mg/m^3}) & 10 & 35 & 55 & 52 & 40 & 37 & 32 & 34
\end{array}
\]
""", CH + "problema 24.5, p. 534.",
rf"""
Integrando $Qc$ (mg/min): ${', '.join(num(v,2) for v in Q25*c25)}$.

Anchos: tres segmentos de 10 min (Simpson 3/8) y cuatro de 5 min (Simpson 1/3 dos veces):
""" + tabla_partes(pM, 2) + rf"""
$M\approx\boxed{{{num(M25,0)}\ \text{{mg}}}}$. Con solo el trapecio, $M={num(Mt25,0)}$ mg. Hay que multiplicar $Q$ por $c$ \emph{{antes}} de integrar: el producto de las integrales no es la integral del producto.
""")

# 26. Chapra 24.34
t26 = np.arange(7) * .2; i26 = np.array([.2, .3683, .3819, .2282, .0486, .0082, .1441]) * 1e-3; C26 = 1e-5
Vc = np.concatenate([[0], np.cumsum(.2 * (i26[1:] + i26[:-1]) / 2)]) / C26
Vs = {k: simp13(i26[:k + 1], .2) / C26 for k in (2, 4, 6)}
ej("Chapra 24.34",
r"""
Si un capacitor inicialmente no tiene carga, el voltaje en sus terminales en función del tiempo es
\[
V(t)=\frac1C\int_0^ti(t)\,dt .
\]
Si $C=10^{-5}$ F, use los datos de corriente siguientes para construir una tabla (y una gráfica) del voltaje en función del tiempo:
\[
\begin{array}{c|ccccccc}
t\ (\mathrm{s}) & 0 & 0.2 & 0.4 & 0.6 & 0.8 & 1 & 1.2\\ \hline
i\ (10^{-3}\ \mathrm{A}) & 0.2 & 0.3683 & 0.3819 & 0.2282 & 0.0486 & 0.0082 & 0.1441
\end{array}
\]
Use la regla del trapecio acumulada y compruebe los valores en $t=0.4$, $0.8$ y $1.2$ s con Simpson 1/3.
""", CH + "problema 24.34, p. 538.",
r"""
Trapecio acumulado: $V(t_k)=V(t_{k-1})+\dfrac{1}{C}\,\dfrac{h}{2}\big[i(t_{k-1})+i(t_k)\big]$, con $h=0.2$ s y $\dfrac{h}{2C}=10^4$ s/F:
\[
\begin{array}{c|ccccccc}
t\ (\mathrm{s}) & """ + " & ".join(num(v, 1) for v in t26) + r"""\\ \hline
V_{\text{trap}}\ (\mathrm{V}) & """ + " & ".join(num(v, 2) for v in Vc) + r"""\\
V_{\text{Simpson}}\ (\mathrm{V}) & 0 & & """ + " & & ".join(num(Vs[k], 2) for k in (2, 4, 6)) + r"""
\end{array}
\]
Por ejemplo, $V(0.4)$ con Simpson 1/3: $\dfrac{1}{10^{-5}}\cdot\dfrac{0.2}{3}\big[0.2+4(0.3683)+0.3819\big]\times10^{-3}=""" + num(Vs[2], 2) + r"""$ V.

El voltaje crece rápido mientras la corriente es grande ($0<t<0.6$ s), casi se estanca cuando $i\approx0$ ($0.8$ a $1$ s) y vuelve a crecer al final. Como la corriente nunca es negativa, el voltaje nunca disminuye. Las dos reglas difieren en menos de 0.5 V.
""")

# 27. Chapra 24.33
i27 = lambda t: (60 - t) ** 2 + (60 - t) * np.sin(np.sqrt(t))
V27 = lambda t: i27(t) * (10 * i27(t) + 2 * i27(t) ** (2 / 3))
vq27 = quad(V27, 0, 60, limit=200)[0] / 60
r27 = [(n, simp13(valores(V27, 0, 60, n)[1], 60 / n) / 60) for n in (6, 12, 24, 48)]
ej("Chapra 24.33",
r"""
La corriente a través de una resistencia está dada por
\[
i(t)=(60-t)^2+(60-t)\sin\big(\sqrt t\big)
\]
y la resistencia depende de la corriente según $R=10i+2i^{2/3}$. Calcule el voltaje promedio entre $t=0$ y $t=60$,
\[
\bar V=\frac{1}{60}\int_0^{60}i(t)R(i)\,dt,
\]
con la regla de Simpson 1/3 de aplicación múltiple: a mano (o con hoja de cálculo) con $n=6$, y con Python para $n=12$, 24 y 48. ¿Cuántas cifras parecen confiables?
""", CH + "problema 24.33, p. 538.",
r"""
El integrando es $V(t)=i\,R=10i^2+2i^{5/3}$. Con $n=6$ ($h=10$):
""" + datos(np.arange(0, 61, 10.), V27(np.arange(0, 61, 10.)), "t", "V(t)", d=0) + rf"""
\[
\bar V=\frac{{1}}{{60}}\cdot\frac{{10}}{{3}}\big[V(0)+4(V(10)+V(30)+V(50))+2(V(20)+V(40))+V(60)\big]={num(r27[0][1],0)}\ \text{{V}}.
\]
\[
\begin{{array}}{{rr}}
n & \bar V\ (\text{{V}})\\ \hline
""" + r"\\ ".join(f"{n} & {num(v,1)}" for n, v in r27) + rf"""
\end{{array}}
\]
El valor converge a $\bar V\approx\boxed{{{num(vq27,0)}\ \text{{V}}}}$ (\texttt{{quad}} da ${num(vq27,1)}$ V), unos ${num(vq27/1e6,3)}\times10^{{6}}$ V. Con $n=6$ el error relativo ya es de {num(et(r27[0][1],vq27),2)}~\%: el término $(60-t)^2$ domina y es suave. La parte con $\sin\sqrt t$ tiene derivadas no acotadas en $t=0$, pero pesa poco. (El voltaje es enorme porque el modelo de $R$ está en ohmios con $i$ de miles de amperios; es un ejercicio de cálculo, no un circuito real.)
""")

# 28. Burden 4.4 22
t28 = np.arange(0, 85, 6.); v28 = np.array([124, 134, 148, 156, 147, 133, 121, 109, 99, 85, 78, 89, 104, 116, 123.])
T28 = trap(v28, 6); S28 = simp13(v28, 6)
ej("Burden 4.4 22",
r"""
Un automóvil da una vuelta a una pista de carreras en 84 segundos. Su rapidez, medida con un radar cada 6 segundos desde el inicio de la vuelta, en pies por segundo, es:
\[
\begin{array}{c|cccccccccccccccc}
t\ (\mathrm{s}) & 0 & 6 & 12 & 18 & 24 & 30 & 36 & 42 & 48 & 54 & 60 & 66 & 72 & 78 & 84\\ \hline
v\ (\mathrm{ft/s}) & 124 & 134 & 148 & 156 & 147 & 133 & 121 & 109 & 99 & 85 & 78 & 89 & 104 & 116 & 123
\end{array}
\]
¿Cuál es la longitud de la pista? Calcúlela con la regla del trapecio y con la regla de Simpson 1/3 de aplicación múltiple, y exprese el resultado también en metros (1 ft = 0.3048 m).
""", BU + "ejercicio 22 del conjunto 4.4, p. 211.",
rf"""
La longitud es la distancia recorrida en una vuelta: $L=\int_0^{{84}}v(t)\,dt$. Hay $n=14$ segmentos de $h=6$ s (par).

Trapecio: $L=\dfrac{{6}}{{2}}\big[124+2(134+148+\cdots+116)+123\big]=3\big[247+2({num(v28[1:-1].sum())})\big]=\boxed{{{num(T28)}\ \text{{ft}}}}$.

Simpson 1/3: suma de impares $={num(v28[1:-1:2].sum())}$, suma de pares interiores $={num(v28[2:-1:2].sum())}$:
\[
L=\frac{{6}}{{3}}\big[124+4({num(v28[1:-1:2].sum())})+2({num(v28[2:-1:2].sum())})+123\big]=\boxed{{{num(S28)}\ \text{{ft}}}}\approx{num(S28*.3048,0)}\ \text{{m}}.
\]
Las dos reglas difieren en menos de 0.1~\%: la pista mide unos {num(S28,-1) if False else num(round(S28,-1))} ft ($\approx{num(S28*.3048/1000,2)}$ km). La rapidez media es $L/84\approx{num(S28/84,1)}$ ft/s.
""")

# 29. Chapra 24.25
t29 = np.arange(0, 15, 2.); q29 = np.array([.1, 5.32, 7.8, 8, 8.03, 6.27, 3.54, .2]); A29, e29 = 150000, .45
S29, S29a, S29b = simp_mult(q29, 2); T29 = trap(q29, 2)
ej("Chapra 24.25",
r"""
Los datos siguientes son mediciones por hora del flujo de calor $q$ (cal/(cm$^2\cdot$h)) en la superficie de un colector solar:
\[
\begin{array}{c|cccccccc}
t\ (\mathrm{h}) & 0 & 2 & 4 & 6 & 8 & 10 & 12 & 14\\ \hline
q\ (\mathrm{cal/(cm^2\cdot h)}) & 0.10 & 5.32 & 7.80 & 8.00 & 8.03 & 6.27 & 3.54 & 0.20
\end{array}
\]
Estime el calor total absorbido por un panel colector de $150\,000$ cm$^2$ durante las 14 horas, si la eficiencia de absorción es $e_{ab}=0.45$ (45~\%). El calor absorbido es $H=e_{ab}\int_0^{14}qA\,dt$. Use la regla del trapecio y la combinación de Simpson 1/3 y 3/8.
""", CH + "problema 24.25, pp. 537--538.",
rf"""
Hay $n=7$ segmentos de $h=2$ h (impar).

Trapecio: $\int q\,dt=\dfrac22\big[0.1+2(5.32+7.8+8+8.03+6.27+3.54)+0.2\big]={num(T29,4)}$ cal/cm$^2$.

Simpson: 1/3 en $[0,8]$ y 3/8 en $[8,14]$:
\[
\frac23\big[0.1+4(5.32+8)+2(7.8)+8.03\big]={num(S29a,4)}
\]
\[
\frac{{3(2)}}{{8}}\big[8.03+3(6.27)+3(3.54)+0.2\big]={num(S29b,4)}
\]
$\int q\,dt\approx{num(S29,4)}$ cal/cm$^2$.

$H=0.45\,(150\,000)\,({num(S29,4)})=\boxed{{{num(e29*A29*S29/1e6,3)}\times10^6\ \text{{cal}}}}$ (con el trapecio, ${num(e29*A29*T29/1e6,3)}\times10^6$ cal), es decir, unos ${num(e29*A29*S29*4.184/1e6,1)}$ MJ. Como $A$ y $e_{{ab}}$ son constantes, salen de la integral.
""")

# ------------------------------------------------------------------ SALIDA
if __name__ == "__main__":
    escribir(EJ, BANCO, "integ", "Integración numérica: trapecio y reglas de Simpson",
             {"basico": [1, 2, 3, 4, 5, 6], "intermedio": [7, 8, 9, 10, 11, 12],
              "avanzado": [13, 14, 15, 16, 17], "codigo": [18, 19, 20, 21, 22],
              "aplicacion": [23, 24, 25, 26, 27, 28, 29]}, "gen_integracion.py")
    print(len(EJ), "ejercicios")
