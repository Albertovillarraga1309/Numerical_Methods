"""Genera bancos/U6-euler-heun (ejercicios.tex y niveles.tex) y ejecuta los programas de codigo/.
Ejecutar: python3 verificacion/U6/gen_euler_heun.py
Todas las cifras se calculan aquí con NumPy; las soluciones analíticas se comprueban con
scipy.integrate.solve_ivp (tolerancias de 1e-12)."""
import math
import os
import numpy as np
from scipy.optimize import brentq
from lib6 import *

BANCO = "U6-euler-heun"
CARPETA = f"{RAIZ}/bancos/{BANCO}/codigo"
EJ = []
def ej(com, enun, fuente, sol):
    EJ.append((com, enun.strip(), fuente, sol.strip()))
def codigo(f):
    return r"\VerbatimInput[fontsize=\small,frame=single]{\RaizBanco bancos/" + BANCO + "/codigo/" + f + "}"
def salida(f):
    return r"\VerbatimInput[fontsize=\small,frame=lines,label=Salida]{\RaizBanco bancos/" + BANCO + "/codigo/" + f.replace(".py", "-salida.txt") + "}"
def comprobar(f, t0, y0, t, yex, tol=1e-8):
    """Comprueba una solución analítica contra solve_ivp."""
    r = referencia(f, t0, y0, np.asarray(t, float))
    assert np.allclose(r, yex, rtol=tol, atol=tol), (r, yex)

EULER = r"$y_{i+1}=y_i+f(t_i,y_i)\,h$"
HEUN = r"""\[
k_1=f(t_i,y_i),\qquad y^0_{i+1}=y_i+k_1h,\qquad k_2=f(t_{i+1},y^0_{i+1}),\qquad y_{i+1}=y_i+\frac{k_1+k_2}{2}\,h
\]"""
PM = r"""\[
k_1=f(t_i,y_i),\qquad y_{i+1/2}=y_i+k_1\frac h2,\qquad k_2=f\!\left(t_i+\tfrac h2,\,y_{i+1/2}\right),\qquad y_{i+1}=y_i+k_2h
\]"""

# ================================================================== BÁSICO
# 1. Burden 5.2 1a y 1d
f1a = lambda t, y: t * np.exp(3 * t) - 2 * y
y1a = lambda t: t * np.exp(3 * t) / 5 - np.exp(3 * t) / 25 + np.exp(-2 * t) / 25
f1d = lambda t, y: np.cos(2 * t) + np.sin(3 * t)
y1d = lambda t: np.sin(2 * t) / 2 - np.cos(3 * t) / 3 + 4 / 3
ta, wa = euler(f1a, 0, 0., 1, .5); td, wd = euler(f1d, 0, 1., 1, .25)
comprobar(f1a, 0, 0., ta, y1a(ta)); comprobar(f1d, 0, 1., td, y1d(td))
ej("Burden 5.2 1a y 1d",
r"""
Use el método de Euler para aproximar la solución de cada problema de valor inicial y compare cada valor con la solución exacta que se indica.

a) $y'=te^{3t}-2y$, \ $0\le t\le1$, \ $y(0)=0$, con $h=0.5$. \ Exacta: $y=\frac15te^{3t}-\frac1{25}e^{3t}+\frac1{25}e^{-2t}$.

b) $y'=\cos2t+\sin3t$, \ $0\le t\le1$, \ $y(0)=1$, con $h=0.25$. \ Exacta: $y=\frac12\sin2t-\frac13\cos3t+\frac43$.
""", BU + "ejercicio 1 (a y d) del conjunto 5.2, p. 273; soluciones exactas del ejercicio 3, p. 274.",
"Euler: " + EULER + r" (ángulos en radianes)." + "\n\na)" + pasos_euler(f1a, 0, 0., .5, 2) +
tabla_err(ta, [("Euler", wa)], y1a(ta)) + "\nb)" + pasos_euler(f1d, 0, 1., .25, 4) +
tabla_err(td, [("Euler", wd)], y1d(td)) + r"""
En a) el error es grande porque $h=0.5$ es un paso muy grande para una solución que crece como $e^{3t}$: Euler usa la pendiente del inicio del intervalo, que subestima el crecimiento. En b) el paso es menor y la solución varía con más suavidad, así que los errores son de centésimas a una décima.
""")

# 2. Burden 5.2 2a y 2b
f2a = lambda t, y: np.exp(t - y); y2a = lambda t: np.log(np.exp(t) + np.e - 1)
f2b = lambda t, y: (1 + t) / (1 + y); y2b = lambda t: np.sqrt(t ** 2 + 2 * t + 6) - 1
t2a, w2a = euler(f2a, 0, 1., 1, .5); t2b, w2b = euler(f2b, 1, 2., 2, .5)
comprobar(f2a, 0, 1., t2a, y2a(t2a)); comprobar(f2b, 1, 2., t2b, y2b(t2b))
ej("Burden 5.2 2a y 2b",
r"""
Use el método de Euler para aproximar la solución de cada problema y calcule el error real en cada nodo.

a) $y'=e^{t-y}$, \ $0\le t\le1$, \ $y(0)=1$, con $h=0.5$. \ Exacta: $y=\ln\left(e^t+e-1\right)$.

b) $y'=\dfrac{1+t}{1+y}$, \ $1\le t\le2$, \ $y(1)=2$, con $h=0.5$. \ Exacta: $y=\sqrt{t^2+2t+6}-1$.
""", BU + "ejercicio 2 (a y b) del conjunto 5.2, p. 274; soluciones exactas del ejercicio 4, p. 274.",
"Euler: " + EULER + ".\n\na)" + pasos_euler(f2a, 0, 1., .5, 2) + tabla_err(t2a, [("Euler", w2a)], y2a(t2a)) +
"\nb)" + pasos_euler(f2b, 1, 2., .5, 2) + tabla_err(t2b, [("Euler", w2b)], y2b(t2b)) + r"""
Con solo dos pasos los errores son de algunas centésimas. En a) Euler sobrestima la solución porque la pendiente $e^{t-y}$ disminuye a lo largo del primer intervalo y Euler usa la del inicio.
""")

# 3. Chapra 25.1 a y b
f3 = lambda t, y: y * t ** 3 - 1.1 * y; y3 = lambda t: np.exp(t ** 4 / 4 - 1.1 * t)
t3a, w3a = euler(f3, 0, 1., 2, .5); t3b, w3b = euler(f3, 0, 1., 2, .25)
comprobar(f3, 0, 1., t3b, y3(t3b))
ej("Chapra 25.1 a y b",
r"""
Resuelva el problema de valor inicial
\[
\frac{dy}{dt}=yt^3-1.1y,\qquad y(0)=1,
\]
en el intervalo de $t=0$ a $2$: a) analíticamente; b) con el método de Euler con $h=0.5$ y con $h=0.25$. Compare los resultados en una tabla.
""", CH + "problema 25.1, incisos a) y b), p. 584.",
r"""
a) La ecuación es separable: $\dfrac{dy}{y}=(t^3-1.1)\,dt\Rightarrow \ln y=\dfrac{t^4}{4}-1.1t+C$. Con $y(0)=1$, $C=0$:
\[
y(t)=e^{t^4/4-1.1t}.
\]
b) Euler con $h=0.5$:""" + pasos_euler(f3, 0, 1., .5, 4) + r"""
Con $h=0.25$ se hacen 8 pasos de la misma forma. Resultados:
""" + tabla_err(t3b, [("Euler h=0.25", w3b)], y3(t3b)) + r"""
\[
\begin{array}{rrrr} t & \text{Euler } h=0.5 & \text{Exacta} & |E|\\ \hline
""" + r"\\ ".join(f"{num(a,6)} & {num(b,6)} & {num(y3(a),6)} & {sig(abs(b-y3(a)),3)}" for a, b in zip(t3a, w3a)) + r"""
\end{array}
\]
La solución baja hasta un mínimo cerca de $t=(1.1)^{1/3}=1.03$ y luego crece rápidamente por el término $t^4$. Euler sigue la forma general, pero en $t=2$ el error es enorme: al reducir $h$ a la mitad pasa de $""" + sig(abs(w3a[-1] - y3(2)), 3) + "$ a $" + sig(abs(w3b[-1] - y3(2)), 3) + r"""$. Todavía no se reduce a la mitad, como correspondería a un método de primer orden, porque estos pasos son grandes frente a la rapidez con que crece $e^{t^4/4}$; el comportamiento $E\propto h$ aparece con pasos más pequeños (con $h=0.03125$ y $0.015625$ los errores son $""" + sig(abs(euler(f3, 0, 1., 2, .03125)[1][-1] - y3(2)), 3) + "$ y $" + sig(abs(euler(f3, 0, 1., 2, .015625)[1][-1] - y3(2)), 3) + r"""$).
""")

# 4. Burden 5.4 1a y 1c (Euler modificado = Heun)
f4c = lambda t, y: 1 + y / t; y4c = lambda t: t * np.log(t) + 2 * t
t4a, w4a = heun(f1a, 0, 0., 1, .5); t4c, w4c = heun(f4c, 1, 2., 2, .25)
comprobar(f4c, 1, 2., t4c, y4c(t4c))
ej("Burden 5.4 1a y 1c",
r"""
Use el método de Heun sin iteración del corrector (Euler modificado) para aproximar la solución de cada problema y compare con los valores exactos:
""" + HEUN + r"""
a) $y'=te^{3t}-2y$, \ $0\le t\le1$, \ $y(0)=0$, con $h=0.5$. \ Exacta: $y=\frac15te^{3t}-\frac1{25}e^{3t}+\frac1{25}e^{-2t}$.

b) $y'=1+y/t$, \ $1\le t\le2$, \ $y(1)=2$, con $h=0.25$. \ Exacta: $y=t\ln t+2t$.
""", BU + "ejercicio 1 (a y c) del conjunto 5.4, p. 291 (Burden llama «método de Euler modificado» al método de Heun de Chapra).",
"a)" + pasos_heun(f1a, 0, 0., .5, 2) + tabla_err(t4a, [("Heun", w4a)], y1a(t4a)) +
"\nb)" + pasos_heun(f4c, 1, 2., .25, 4) + tabla_err(t4c, [("Heun", w4c)], y4c(t4c)) + r"""
En a) Heun casi no mejora a Euler con el mismo paso (Euler da $|E|\approx""" + sig(abs(wa[-1] - y1a(1)), 3) + r"""$ en $t=1$): $h=0.5$ es demasiado grande para una solución que crece como $e^{3t}$ y ningún método de segundo orden puede seguirla con dos pasos. En b), donde la solución es suave, los errores son de centésimas o menos.
""")

# 5. Burden 5.4 5 (punto medio en 1b y 1d)
f5b = lambda t, y: 1 + (t - y) ** 2; y5b = lambda t: t + 1 / (1 - t)
t5b, w5b = pm(f5b, 2, 1., 3, .5); t5d, w5d = pm(f1d, 0, 1., 1, .25)
comprobar(f5b, 2, 1., t5b, y5b(t5b))
ej("Burden 5.4 5 (1b y 1d)",
r"""
Use el método del punto medio para aproximar la solución de cada problema y compare con los valores exactos:
""" + PM + r"""
a) $y'=1+(t-y)^2$, \ $2\le t\le3$, \ $y(2)=1$, con $h=0.5$. \ Exacta: $y=t+\dfrac1{1-t}$.

b) $y'=\cos2t+\sin3t$, \ $0\le t\le1$, \ $y(0)=1$, con $h=0.25$. \ Exacta: $y=\frac12\sin2t-\frac13\cos3t+\frac43$.
""", BU + "ejercicio 5 del conjunto 5.4 (método del punto medio aplicado a los problemas b y d del ejercicio 1), pp. 291--292.",
"a)" + pasos_pm(f5b, 2, 1., .5, 2) + tabla_err(t5b, [("Punto medio", w5b)], y5b(t5b)) +
"\nb) Aquí $f$ no depende de $y$, así que $k_2=f(t_i+h/2)$: el método es la regla del punto medio para integrales." +
pasos_pm(f1d, 0, 1., .25, 4) + tabla_err(t5d, [("Punto medio", w5d)], y1d(t5d)) + r"""
Los errores son de centésimas, menores que los de Euler con el mismo paso (en b), Euler da un error de hasta $""" + sig(abs(wd[-1] - y1d(1)), 2) + r"""$).
""")

# 6. Chapra 25.2 a, b, c
f6 = lambda x, y: (1 + 4 * x) * np.sqrt(y); y6 = lambda x: (1 + x / 2 + x ** 2) ** 2
t6, e6 = euler(f6, 0, 1., 1, .25); _, h6 = heun(f6, 0, 1., 1, .25)
comprobar(f6, 0, 1., t6, y6(t6))
ej("Chapra 25.2 a, b y c",
r"""
Resuelva el problema siguiente en el intervalo de $x=0$ a $1$, con un tamaño de paso de $0.25$:
\[
\frac{dy}{dx}=(1+4x)\sqrt y,\qquad y(0)=1.
\]
a) Analíticamente. b) Con el método de Euler. c) Con el método de Heun sin iteración del corrector. Compare los errores de b) y c).
""", CH + "problema 25.2, incisos a), b) y c), p. 584.",
r"""
a) Separando variables: $\dfrac{dy}{\sqrt y}=(1+4x)\,dx\Rightarrow 2\sqrt y=x+2x^2+C$; con $y(0)=1$, $C=2$:
\[
y=\left(1+\frac x2+x^2\right)^2.
\]
b) Euler:""" + pasos_euler(f6, 0, 1., .25, 4, nt="x") + r"""
c) Heun:""" + pasos_heun(f6, 0, 1., .25, 4, nt="x") +
tabla_err(t6, [("Euler", e6), ("Heun", h6)], y6(t6), nt="x") + r"""
En $x=1$ el error de Euler es unas """ + num(abs(e6[-1] - y6(1)) / abs(h6[-1] - y6(1)), 0) + r""" veces el de Heun: con el mismo paso, el método de segundo orden es mucho más exacto, a cambio de evaluar $f$ dos veces por paso.
""")

# ================================================================== INTERMEDIO
# 7. Burden 5.2 11a
hs7 = [.2, .1, .05]; w7 = [5 + (1 - h) ** round(5 / h) for h in hs7]; ex7 = 5 + np.exp(-5)
for h, w in zip(hs7, w7):
    assert abs(euler(lambda t, y: -y + t + 1, 0, 1., 5, h)[1][-1] - w) < 1e-12
E7 = [ex7 - w for w in w7]
ej("Burden 5.2 11a",
r"""
Considere el problema de valor inicial
\[
y'=-y+t+1,\qquad 0\le t\le5,\qquad y(0)=1,
\]
cuya solución exacta es $y(t)=e^{-t}+t$.

a) Calcule a mano los dos primeros pasos de Euler con $h=0.2$.

b) Demuestre que los valores de Euler con paso $h$ son $w_i=t_i+(1-h)^i$. (Sugerencia: escriba $w_i=t_i+c_i$ y encuentre una relación entre $c_{i+1}$ y $c_i$.)

c) Use b) para aproximar $y(5)$ con $h=0.2$, $0.1$ y $0.05$. Calcule el error en cada caso y el cociente entre errores consecutivos. ¿Qué orden de convergencia muestra el método?
""", BU + "ejercicio 11a del conjunto 5.2, p. 275 (incisos a y b agregados).",
r"""
a) $w_1=1+0.2(-1+0+1)=1$; \ $w_2=1+0.2(-1+0.2+1)=1.04$. (Exactos: $y(0.2)=""" + num(np.exp(-.2) + .2, 6) + r"$, $y(0.4)=" + num(np.exp(-.4) + .4, 6) + r"""$.)

b) Con $w_i=t_i+c_i$:
\[
t_{i+1}+c_{i+1}=t_i+c_i+h\bigl(-(t_i+c_i)+t_i+1\bigr)=t_i+h+c_i(1-h)\ \Rightarrow\ c_{i+1}=(1-h)c_i .
\]
Como $c_0=w_0-t_0=1$, $c_i=(1-h)^i$ y $w_i=t_i+(1-h)^i$.

c) En $t=5$, $i=5/h$ y $y(5)=5+e^{-5}=""" + num(ex7, 8) + r"""$:
\[
\begin{array}{cccc} h & w=5+(1-h)^{5/h} & E=y(5)-w & E(2h)/E(h)\\ \hline
""" + r"\\ ".join(f"{num(h,2)} & {num(w,8)} & {sig(E,4)} & " + (num(E7[k-1] / E, 3) if k else "") for k, (h, w, E) in enumerate(zip(hs7, w7, E7))) + r"""
\end{array}
\]
El error se reduce aproximadamente a la mitad cuando $h$ se divide entre dos: Euler es de primer orden, $E=O(h)$. Observe que $(1-h)^{5/h}\to e^{-5}$ cuando $h\to0$, así que el método converge a la solución exacta.
""")

# 8. Burden 5.2 1c y 3c con la cota del teorema 5.9
t8, w8 = euler(f4c, 1, 2., 2, .25); cota8 = .25 * 1 / 2 * (np.exp(t8 - 1) - 1)
E8 = np.abs(y4c(t8) - w8); assert np.all(E8 <= cota8 + 1e-15)
ej("Burden 5.2 1c y 3c",
r"""
Considere el problema $y'=1+y/t$, \ $1\le t\le2$, \ $y(1)=2$, cuya solución exacta es $y=t\ln t+2t$.

a) Aproxime la solución con el método de Euler y $h=0.25$.

b) El error de Euler cumple la cota (teorema 5.9 de Burden y Faires)
\[
|y(t_i)-w_i|\le\frac{hM}{2L}\left[e^{L(t_i-a)}-1\right],
\]
donde $L$ es una constante de Lipschitz de $f$ respecto a $y$ (se puede tomar $L=\max|\partial f/\partial y|$) y $M=\max|y''(t)|$ en $[a,b]$. Determine $L$ y $M$ para este problema y compare el error real en cada nodo con la cota.
""", BU + "ejercicios 1c y 3c del conjunto 5.2, pp. 273--274 (cota: teorema 5.9, ecuación 5.10, p. 271).",
"a)" + pasos_euler(f4c, 1, 2., .25, 4) + r"""
b) $\partial f/\partial y=1/t\le1$ en $[1,2]$, así que $L=1$. Como $y'=\ln t+3$ y $y''=1/t$, $M=\max_{[1,2]}1/t=1$. La cota queda $\dfrac{0.25}{2}\left(e^{t_i-1}-1\right)$:
""" + tabla([("t_i", t8), ("w_i", w8), ("y(t_i)", y4c(t8)), (r"|y(t_i)-w_i|", [sig(v, 4) for v in E8]), (r"\text{Cota}", [sig(v, 4) for v in cota8])]) + r"""
El error real siempre es menor que la cota, como garantiza el teorema. La cota crece exponencialmente con $t$ y es pesimista (aquí, unas """ + num(cota8[-1] / E8[-1], 1) + r""" veces el error real en $t=2$), pero muestra que el error global de Euler es proporcional a $h$.
""")

# 9. Burden 5.4 27
h9 = .2; t9, H9 = heun(lambda t, y: -y + t + 1, 0, 1., 1, h9); _, P9 = pm(lambda t, y: -y + t + 1, 0, 1., 1, h9)
R9 = 1 - h9 + h9 ** 2 / 2
assert np.allclose(H9, P9) and np.allclose(H9, t9 + R9 ** np.arange(len(t9)))
ej("Burden 5.4 27",
r"""
Para el problema de valor inicial
\[
y'=-y+t+1,\qquad 0\le t\le1,\qquad y(0)=1\qquad(\text{exacta: }y=e^{-t}+t),
\]
a) demuestre que el método del punto medio y el método de Heun sin iteración (Euler modificado) dan las mismas aproximaciones para cualquier $h$. ¿Por qué ocurre esto?

b) Calcule los valores con $h=0.2$ y compárelos con la solución exacta.
""", BU + "ejercicio 27 del conjunto 5.4, p. 292 (inciso b agregado).",
r"""
a) Sea $k_1=f(t_i,w_i)=-w_i+t_i+1$.

Heun: $k_2=f(t_i+h,\,w_i+hk_1)=-(w_i+hk_1)+t_i+h+1=k_1-hk_1+h$, así que
\[
w_{i+1}=w_i+\frac h2(k_1+k_2)=w_i+hk_1-\frac{h^2}{2}k_1+\frac{h^2}{2}.
\]
Punto medio: $k_2=f\!\left(t_i+\tfrac h2,\,w_i+\tfrac h2k_1\right)=k_1-\tfrac h2k_1+\tfrac h2$, así que
\[
w_{i+1}=w_i+hk_2=w_i+hk_1-\frac{h^2}{2}k_1+\frac{h^2}{2}.
\]
Son idénticos. La razón es que $f$ es lineal en $t$ y en $y$, con $\partial f/\partial t=1$ y $\partial f/\partial y=-1$ constantes: cualquier método de Runge-Kutta de segundo orden reproduce exactamente la serie de Taylor de segundo orden, $w_{i+1}=w_i+hf+\frac{h^2}{2}\left(f_t+f\,f_y\right)$, porque la evaluación de $f$ en cualquier punto intermedio es exacta (no hay términos de orden superior). Si $f$ no es lineal, los métodos difieren en términos de orden $h^3$.

b) Al sustituir $w_i=t_i+c_i$ se obtiene $c_{i+1}=\left(1-h+\tfrac{h^2}{2}\right)c_i=""" + num(R9, 4) + r"""\,c_i$, es decir, $w_i=t_i+(""" + num(R9, 4) + r""")^i$:
""" + tabla_err(t9, [("Heun = punto medio", H9)], np.exp(-t9) + t9) + r"""
El factor $1-h+h^2/2$ coincide con los tres primeros términos de la serie de $e^{-h}$; por eso los errores son de solo $10^{-4}$.
""")

# 10. Burden 5.4 3d y 7d
f10 = lambda t, y: -5 * y + 5 * t ** 2 + 2 * t; y10 = lambda t: t ** 2 + np.exp(-5 * t) / 3
t10, H10 = heun(f10, 0, 1 / 3, 1, .1); _, P10 = pm(f10, 0, 1 / 3, 1, .1); _, E10 = euler(f10, 0, 1 / 3, 1, .1)
comprobar(f10, 0, 1 / 3, t10, y10(t10))
ej("Burden 5.4 3d y 7d",
r"""
Aproxime la solución de
\[
y'=-5y+5t^2+2t,\qquad 0\le t\le1,\qquad y(0)=\tfrac13,
\]
con $h=0.1$, usando a) el método de Heun sin iteración y b) el método del punto medio. Compare con la solución exacta $y=t^2+\frac13e^{-5t}$ y con el método de Euler. Muestre el primer paso de cada método.
""", BU + "ejercicios 3d y 7d del conjunto 5.4, pp. 291--292.",
r"""
Primer paso de Heun:""" + pasos_heun(f10, 0, 1 / 3, .1, 1) + r"Primer paso del punto medio:" + pasos_pm(f10, 0, 1 / 3, .1, 1) +
tabla_err(t10, [("Euler", E10), ("Heun", H10), ("Punto medio", P10)], y10(t10)) + r"""
Los dos métodos de segundo orden tienen errores de una centésima o menos, unas cinco veces menores que los de Euler. Aquí el punto medio es algo mejor que Heun. Con $h=0.1$, $\lambda h=-0.5$: el término transitorio $e^{-5t}$ se amortigua bien con los tres métodos (Euler multiplica ese término por $1-0.5=0.5$ en cada paso y los métodos de segundo orden por $1-0.5+0.125=0.625$, frente a $e^{-0.5}=0.607$ exacto).
""")

# 11. Burden 5.4 3a, 7a y 17a
f11 = lambda t, y: y / t - (y / t) ** 2; y11 = lambda t: t / (1 + np.log(t))
t11, H11 = heun(f11, 1, 1., 2, .1); _, P11 = pm(f11, 1, 1., 2, .1)
comprobar(f11, 1, 1., t11, y11(t11))
def interp(t, w, x):
    return float(np.interp(x, t, w))
pts11 = [1.25, 1.93]
ej("Burden 5.4 3a, 7a y 17a",
r"""
Considere $y'=\dfrac yt-\left(\dfrac yt\right)^2$, \ $1\le t\le2$, \ $y(1)=1$, cuya solución exacta es $y=\dfrac{t}{1+\ln t}$.

a) Aproxime la solución con $h=0.1$ con el método de Heun sin iteración y con el método del punto medio. Compare con la solución exacta.

b) Use los resultados de a) e interpolación lineal para aproximar $y(1.25)$ y $y(1.93)$, y compare con los valores exactos.
""", BU + "ejercicios 3a, 7a y 17a del conjunto 5.4, pp. 291--292.",
r"a) Primer paso de Heun:" + pasos_heun(f11, 1, 1., .1, 1) +
tabla_err(t11, [("Heun", H11), ("Punto medio", P11)], y11(t11)) + r"""
b) Interpolación lineal entre los nodos vecinos; por ejemplo, $y(1.25)\approx\frac12\left[w(1.2)+w(1.3)\right]$:
\[
\begin{array}{ccccc} t & \text{Heun} & \text{Punto medio} & \text{Exacta} & |E|_{\text{Heun}}\\ \hline
""" + r"\\ ".join(f"{num(x,2)} & {num(interp(t11,H11,x),6)} & {num(interp(t11,P11,x),6)} & {num(y11(x),6)} & {sig(abs(interp(t11,H11,x)-y11(x)),3)}" for x in pts11) + r"""
\end{array}
\]
Los errores en los nodos son del orden de $10^{-4}$; al interpolar se agrega el error de la recta entre nodos, del orden de $\frac{h^2}{8}|y''|$, que aquí es comparable al del método.
""")

# 12. Burden 5.4 4c y 8c
f12 = lambda t, y: (y ** 2 + y) / t; y12 = lambda t: 2 * t / (1 - 2 * t)
t12, H12 = heun(f12, 1, -2., 3, .2); _, P12 = pm(f12, 1, -2., 3, .2)
comprobar(f12, 1, -2., t12, y12(t12), tol=1e-7)
ej("Burden 5.4 4c y 8c",
r"""
Aproxime la solución de
\[
y'=\frac{y^2+y}{t},\qquad 1\le t\le3,\qquad y(1)=-2,
\]
con $h=0.2$, mediante a) el método de Heun sin iteración y b) el método del punto medio. Compare con la solución exacta $y=\dfrac{2t}{1-2t}$. ¿Cuál de los dos métodos es mejor en este problema?
""", BU + "ejercicios 4c y 8c del conjunto 5.4, pp. 291--292.",
r"Primer paso de Heun:" + pasos_heun(f12, 1, -2., .2, 1) + "Primer paso del punto medio:" + pasos_pm(f12, 1, -2., .2, 1) +
tabla_err(t12, [("Heun", H12), ("Punto medio", P12)], y12(t12)) + r"""
La solución exacta tiende a $-1$ y los dos métodos la siguen bien. El error mayor está en los primeros pasos, donde la solución cambia más rápido. En este problema el punto medio tiene errores """ + ("menores" if abs(P12 - y12(t12)).max() < abs(H12 - y12(t12)).max() else "mayores") + r""" que Heun; los dos son de segundo orden y cuál es mejor depende del problema.
""")

# ================================================================== AVANZADO
# 13. Burden 5.2 12
ej("Burden 5.2 12",
r"""
Considere el problema $y'=-10y$, \ $0\le t\le2$, \ $y(0)=1$, cuya solución es $y=e^{-10t}$.

a) ¿Qué ocurre cuando se aplica el método de Euler con $h=0.1$? Calcule los primeros pasos.

b) Repita con $h=0.05$, $h=0.15$ y $h=0.25$ (tres o cuatro pasos de cada uno).

c) Demuestre que Euler aplicado a $y'=-\lambda y$ ($\lambda>0$) da $w_i=(1-\lambda h)^i$ y deduzca para qué valores de $h$ la aproximación decae a cero, como la solución verdadera.

d) ¿Contradice este comportamiento la cota de error del teorema 5.9, $|y(t_i)-w_i|\le\frac{hM}{2L}\left[e^{L(t_i-a)}-1\right]$?
""", BU + "ejercicio 12 del conjunto 5.2, p. 275 (incisos b, c y d agregados).",
r"""
c) $w_{i+1}=w_i+h(-\lambda w_i)=(1-\lambda h)w_i\Rightarrow w_i=(1-\lambda h)^iw_0=(1-\lambda h)^i$. La aproximación tiende a cero si y solo si $|1-\lambda h|<1$, es decir, $0<h<2/\lambda$. Si además se quiere que no oscile (que sea positiva, como la solución), se necesita $h<1/\lambda$. Aquí $\lambda=10$: estable para $h<0.2$ y sin oscilación para $h<0.1$.

a) Con $h=0.1$ el factor es $1-10(0.1)=0$: $w_1=w_2=\dots=0$. La aproximación cae a cero en un solo paso; no explota, pero no sigue la curva ($y(0.1)=""" + num(np.exp(-1), 4) + r"""$).

b)
\[
\begin{array}{ccl} h & 1-10h & w_1,\ w_2,\ w_3,\ w_4\\ \hline
0.05 & 0.5 & 0.5,\ 0.25,\ 0.125,\ 0.0625\quad(\text{exacta: } """ + ", ".join(num(np.exp(-10 * .05 * k), 4) for k in range(1, 5)) + r""")\\
0.15 & -0.5 & -0.5,\ 0.25,\ -0.125,\ 0.0625\quad(\text{oscila, pero decae})\\
0.25 & -1.5 & -1.5,\ 2.25,\ -3.375,\ 5.0625\quad(\text{oscila y crece: inestable})
\end{array}
\]
Con $h=0.25$, en $t=2$ (8 pasos) se obtiene $(-1.5)^8=""" + num(1.5 ** 8, 4) + r"""$, cuando el valor verdadero es $e^{-20}\approx2\times10^{-9}$.

d) No. Para este problema $L=|\partial f/\partial y|=10$ y $M=\max|y''|=\max100e^{-10t}=100$, así que la cota en $t=2$ con $h=0.1$ es $\frac{0.1(100)}{20}\left(e^{20}-1\right)\approx""" + sig(.1 * 100 / 20 * (np.exp(20) - 1), 3) + r"""$: es enorme y cualquier aproximación la cumple. El teorema garantiza convergencia cuando $h\to0$, pero no dice nada útil para pasos grandes; el criterio práctico es el de estabilidad, $h<2/\lambda$.
""")

# 14. Burden 5.2 15
def fl(x, n=4):
    """Redondeo a n cifras significativas."""
    if x == 0: return 0.
    return float(f"{x:.{n-1}e}")
def euler_fl(h, n=4):
    N = int(round(1 / h)); w = 0.
    for i in range(N):
        w = fl(w + fl(h * fl(1 - w, n), n), n)
    return w
N14 = 3; d14 = 5 * 10.0 ** -(N14 + 1); h14 = math.sqrt(2 * d14 / 1); E14 = h14 / 2 + d14 / h14
def cota(h): return (h / 2 + d14 / h) * (np.e - 1) + d14 * np.e
cota14 = cota(h14); hs14 = (.1, .01, .001)
reales14 = {h: abs((1 - np.exp(-1)) - euler_fl(h, N14)) for h in hs14}
sinred14 = {h: abs((1 - np.exp(-1)) - euler(lambda t, y: -y + 1, 0, 0., 1, h)[1][-1]) for h in hs14}
assert all(reales14[h] <= cota(h) for h in hs14) and reales14[.001] > 50 * sinred14[.001]
ej("Burden 5.2 15",
r"""
Cuando se usa aritmética de $n$ cifras, cada paso de Euler agrega un error de redondeo $\delta_i$, con $|\delta_i|<\delta$. Entonces el error cumple (teorema 5.10 de Burden y Faires)
\[
|y(t_i)-u_i|\le\frac1L\left(\frac{hM}{2}+\frac\delta h\right)\left[e^{L(t_i-a)}-1\right]+|\delta_0|e^{L(t_i-a)} .
\]
Sea $E(h)=\dfrac{hM}{2}+\dfrac\delta h$ y considere el problema $y'=-y+1$, \ $0\le t\le1$, \ $y(0)=0$ (exacta: $y=1-e^{-t}$).

a) Calcule el valor de $h$ que minimiza $E(h)$, suponiendo $\delta=5\times10^{-(n+1)}$ con aritmética de $n=3$ cifras significativas.

b) Con el $h$ óptimo, use la desigualdad anterior para calcular el error mínimo que se puede garantizar en $t=1$ (tome $|\delta_0|=\delta$).

c) Calcule $y(1)$ con Euler y $h=0.1$, $0.01$ y $0.001$, redondeando el resultado de cada operación a 3 cifras significativas. Compare los errores reales con la cota de cada $h$ y explique los resultados.
""", BU + "ejercicio 15 del conjunto 5.2, p. 275 (teorema 5.10 y ecuación 5.14, p. 273; se fijó $n=3$ y se agregó $h=0.001$).",
r"""
a) $f(t,y)=1-y$: $L=|\partial f/\partial y|=1$; $y''=-e^{-t}$, así que $M=1$. Con $n=3$, $\delta=5\times10^{-4}$.
\[
E'(h)=\frac M2-\frac{\delta}{h^2}=0\ \Rightarrow\ h=\sqrt{\frac{2\delta}{M}}=\sqrt{10^{-3}}=""" + num(h14, 4) + r""".
\]
Para pasos menores, el redondeo domina y la cota crece.

b) $E(""" + num(h14, 4) + r""")=""" + num(E14, 4) + r"""$, y en $t=1$:
\[
|y(1)-u|\le """ + num(E14, 4) + r"""\,(e-1)+5\times10^{-4}e=""" + sig(cota14, 4) + r""".
\]
c) Exacta: $y(1)=1-e^{-1}=""" + num(1 - np.exp(-1), 6) + r"""$. Por ejemplo, con $h=0.001$ y $u=0.500$: $1-u=0.5$, $h(1-u)=0.0005$ y $0.500+0.0005=0.5005$, que con 3 cifras queda $0.500$ (o $0.501$, según la regla de redondeo): el incremento se pierde.
\[
\begin{array}{ccccc} h & u(1)\ (3\text{ cifras}) & |\text{error}| & \text{Cota} & |\text{error}|\ \text{sin redondeo}\\ \hline
""" + r"\\ ".join(f"{num(h,3)} & {num(euler_fl(h, N14),3)} & {sig(reales14[h],3)} & {sig(cota(h),3)} & {sig(sinred14[h],3)}" for h in hs14) + r"""
\end{array}
\]
Con $h=0.1$ y $h=0.01$ domina el error de truncamiento y el resultado casi no cambia por el redondeo. Con $h=0.001$ el incremento de cada paso es menor que la mitad de la última cifra que se conserva y la aproximación se estanca en $0.5$: el error es unas 70 veces mayor que con $h=0.01$. Reducir $h$ más allá del óptimo empeora el resultado. Los errores reales siempre quedan por debajo de la cota. En doble precisión ($\delta\approx10^{-16}$) el $h$ óptimo es del orden de $10^{-8}$, así que en la práctica el redondeo rara vez limita a Euler.
""")

# 15. Burden 5.2 9
f15 = lambda t, y: 2 * y / t + t ** 2 * np.exp(t); y15 = lambda t: t ** 2 * (np.exp(t) - np.e)
t15, w15 = euler(f15, 1, 0., 2, .1); comprobar(f15, 1, 0., t15, y15(t15))
M15 = (4 + 8 + 2) * np.exp(2) - 2 * np.e; h15 = 0.1 * 2 * 2 / (M15 * (np.exp(2) - 1))
pts15 = [1.04, 1.55, 1.97]
ej("Burden 5.2 9",
r"""
Dado el problema de valor inicial
\[
y'=\frac2t\,y+t^2e^t,\qquad 1\le t\le2,\qquad y(1)=0,
\]
con solución exacta $y=t^2\left(e^t-e\right)$:

a) Use el método de Euler con $h=0.1$ y compare con los valores exactos.

b) Use los resultados de a) e interpolación lineal para aproximar $y(1.04)$, $y(1.55)$ y $y(1.97)$, y compare con los valores exactos.

c) Use la cota $|y(t_i)-w_i|\le\frac{hM}{2L}\left[e^{L(t_i-a)}-1\right]$ para calcular el valor de $h$ necesario para que $|y(t_i)-w_i|\le0.1$ en todo el intervalo.
""", BU + "ejercicio 9 del conjunto 5.2, pp. 274--275 (cota: ecuación 5.10, p. 271).",
r"a) Primeros pasos:" + pasos_euler(f15, 1, 0., .1, 2) + tabla_err(t15, [("Euler", w15)], y15(t15)) + r"""
b)
\[
\begin{array}{cccc} t & \text{interpolado} & \text{exacto} & |E|\\ \hline
""" + r"\\ ".join(f"{num(x,2)} & {num(interp(t15,w15,x),6)} & {num(y15(x),6)} & {sig(abs(interp(t15,w15,x)-y15(x)),3)}" for x in pts15) + r"""
\end{array}
\]
c) $\partial f/\partial y=2/t\le2$ en $[1,2]$, así que $L=2$. Como $y''=(t^2+4t+2)e^t-2e$ es creciente, $M=y''(2)=14e^2-2e=""" + num(M15, 4) + r"""$. La cota es máxima en $t=2$:
\[
\frac{hM}{2L}\left(e^{2}-1\right)\le0.1\ \Rightarrow\ h\le\frac{0.4}{M\left(e^2-1\right)}=""" + sig(h15, 3) + r""".
\]
Es una exigencia muy fuerte (más de 1000 pasos), porque la cota es pesimista: con $h=0.1$ el error real en $t=2$ ya es de """ + num(abs(w15[-1] - y15(2)), 2) + r""", mientras que con $h=1/1600$ (que cumple la condición) el error real en $t=2$ sería de """ + num(abs(euler(f15, 1, 0., 2, 1 / 1600)[1][-1] - y15(2)), 4) + r""".
""")

# 16. Chapra 25.6 adaptado: orden observado
f16 = lambda t, y: -2 * y + t ** 2; y16 = lambda t: t ** 2 / 2 - t / 2 + .25 + .75 * np.exp(-2 * t)
comprobar(f16, 0, 1., [1, 2, 3], y16(np.array([1, 2, 3.])))
hs16 = [.5, .25, .125]
Ee16 = [abs(euler(f16, 0, 1., 3, h)[1][-1] - y16(3)) for h in hs16]
Ep16 = [abs(pm(f16, 0, 1., 3, h)[1][-1] - y16(3)) for h in hs16]
we16 = [euler(f16, 0, 1., 3, h)[1][-1] for h in hs16]; wp16 = [pm(f16, 0, 1., 3, h)[1][-1] for h in hs16]
ej("Chapra 25.6 (adaptado)",
r"""
Considere el problema
\[
\frac{dy}{dt}=-2y+t^2,\qquad y(0)=1,\qquad 0\le t\le3.
\]
a) Verifique que $y=\frac{t^2}{2}-\frac t2+\frac14+\frac34e^{-2t}$ es la solución exacta.

b) Calcule $y(3)$ con el método de Euler y con el método del punto medio, con $h=0.5$, $0.25$ y $0.125$.

c) Para cada método calcule el error en $t=3$, el cociente entre errores consecutivos y el orden observado $p\approx\log_2\bigl(E(h)/E(h/2)\bigr)$. ¿Coincide con el orden teórico?

d) Con $h=0.5$, ¿qué tiene de particular el método de Euler en este problema?
""", CH + "problema 25.6, p. 584 (en el libro se pide RK de tercer orden; aquí se usan Euler y punto medio para estudiar el orden).",
r"""
a) $y'=t-\frac12-\frac32e^{-2t}$ y $-2y+t^2=-t^2+t-\frac12-\frac32e^{-2t}+t^2=t-\frac12-\frac32e^{-2t}$. Además $y(0)=\frac14+\frac34=1$. Exacta: $y(3)=""" + num(y16(3), 6) + r"""$.

b) y c)
\[
\begin{array}{c|ccc|ccc}
 & \multicolumn{3}{c|}{\text{Euler}} & \multicolumn{3}{c}{\text{Punto medio}}\\
h & y(3) & |E| & p & y(3) & |E| & p\\ \hline
""" + r"\\ ".join(f"{num(h,3)} & {num(we16[k],6)} & {sig(Ee16[k],3)} & " + (num(np.log2(Ee16[k-1]/Ee16[k]),2) if k else "") +
                   f" & {num(wp16[k],6)} & {sig(Ep16[k],3)} & " + (num(np.log2(Ep16[k-1]/Ep16[k]),2) if k else "") for k, h in enumerate(hs16)) + r"""
\end{array}
\]
Al reducir $h$, el orden observado se acerca a 1 en Euler y a 2 en el punto medio, como predice la teoría (error global $O(h)$ y $O(h^2)$). Con pasos grandes la estimación del orden todavía no es exacta porque los términos de orden superior pesan.

d) Con $h=0.5$, $1-2h=0$: Euler da $y_{i+1}=y_i(1-2h)+h\,t_i^2=0.5\,t_i^2$, es decir, «olvida» el valor anterior en cada paso. Es el límite de la zona sin oscilaciones ($h<1/\lambda=0.5$); con $h>1$ ($|1-2h|>1$) Euler sería inestable.
""")

# 17. Chapra 25.2 adaptado: Heun iterado
x17 = [0, .25, .5, .75, 1.]; it17 = []
w = 1.; filas17 = []
for i in range(4):
    x0, x1 = x17[i], x17[i + 1]; k1 = f6(x0, w); yn = w + .25 * k1; seq = [yn]
    while True:
        nuevo = w + .25 * (k1 + f6(x1, yn)) / 2; ea = abs((nuevo - yn) / nuevo) * 100; yn = nuevo; seq.append(yn)
        if ea <= .01: break
    # punto fijo exacto: s = sqrt(y_{i+1}); s^2 - (h/2)(1+4x1) s - C = 0
    C = w + .25 / 2 * k1; b = .25 / 2 * (1 + 4 * x1); s = (b + math.sqrt(b * b + 4 * C)) / 2
    filas17.append((x1, seq, s * s, len(seq) - 1)); w = yn
primer17 = filas17[0][1]
ej("Chapra 25.2 (adaptado): Heun iterado",
r"""
Para el problema $\dfrac{dy}{dx}=(1+4x)\sqrt y$, $y(0)=1$, cuya solución exacta es $y=\left(1+\frac x2+x^2\right)^2$, aplique el método de Heun \emph{con iteración del corrector} con $h=0.25$ de $x=0$ a $1$:
\[
y^0_{i+1}=y_i+f(x_i,y_i)h,\qquad y^{j}_{i+1}=y_i+\frac{f(x_i,y_i)+f\!\left(x_{i+1},y^{j-1}_{i+1}\right)}{2}\,h,
\]
iterando hasta que $|\varepsilon_a|=\left|\dfrac{y^j_{i+1}-y^{j-1}_{i+1}}{y^j_{i+1}}\right|100\%\le0.01\%$.

a) Muestre las iteraciones del primer paso.

b) El corrector iterado converge a la solución de la ecuación implícita del trapecio, $y_{i+1}=y_i+\frac h2\left[f(x_i,y_i)+f(x_{i+1},y_{i+1})\right]$. En este problema esa ecuación se puede resolver exactamente: con $s=\sqrt{y_{i+1}}$ resulta una ecuación cuadrática en $s$. Resuélvala en el primer paso y compare con a).

c) Complete la tabla hasta $x=1$ y compare los errores con los de Heun sin iteración. ¿Mejora la solución al iterar?
""", CH + "problema 25.2, p. 584 (adaptado: corrector iterado; criterio de la ecuación 25.17, p. 562).",
r"""
a) $k_1=f(0,1)=1$, $y^0_1=1+1(0.25)=1.25$. Iteraciones del corrector:
\[
\begin{array}{lll}
""" + r"\\ ".join(" & ".join(rf"y^{{{j}}}_1={num(v,7)}" for j, v in list(enumerate(primer17))[k:k + 3]) for k in range(0, len(primer17), 3)) + r"""
\end{array}
\]
""" + rf"""Se necesitaron {len(primer17)-1} iteraciones del corrector para llegar a $|\varepsilon_a|\le0.01\%$.

b) Con $C=y_0+\frac h2f(x_0,y_0)=1+0.125(1)=1.125$ y $b=\frac h2(1+4x_1)=0.125(2)=0.25$, la ecuación $s^2=C+bs$ da
\[
s=\frac{{b+\sqrt{{b^2+4C}}}}{{2}}={num(math.sqrt(filas17[0][2]),7)},\qquad y_1=s^2={num(filas17[0][2],7)},
\]
el mismo valor al que convergen las iteraciones.

c)
""" + tabla([("x", [r[0] for r in filas17]), (r"\text{Iteraciones}", [str(r[3]) for r in filas17]), (r"\text{Heun iterado}", [r[1][-1] for r in filas17]),
             (r"\text{Heun 1 iter.}", h6[1:]), (r"\text{Exacta}", y6(np.array(x17[1:]))),
             (r"|E|\ \text{iterado}", [sig(abs(r[1][-1] - y6(r[0])), 3) for r in filas17]), (r"|E|\ \text{1 iter.}", [sig(abs(a - y6(x)), 3) for a, x in zip(h6[1:], x17[1:])])]) + r"""
Iterar el corrector cuesta varias evaluaciones de $f$ por paso y converge a la solución del trapecio implícito, que tiene su propio error de truncamiento de orden $h^2$. En este problema """ + ("mejora" if abs(filas17[-1][1][-1] - y6(1)) < abs(h6[-1] - y6(1)) else "no mejora") + r""" el resultado en $x=1$; para mejorar de verdad hay que reducir $h$ o usar un método de mayor orden (RK4).
""")

# ================================================================== CÓDIGO
os.makedirs(CARPETA, exist_ok=True)
def programa(nombre, texto):
    with open(f"{CARPETA}/{nombre}", "w") as f:
        f.write(texto.lstrip())
    return ejecutar(CARPETA, nombre)

# 18. Chapra 25.11 y 25.12
out = programa("U6-euler.py", r'''
# Método de Euler para y' = f(x, y)   (Chapra, fig. 25.7; problemas 25.11 y 25.12)
import numpy as np


def euler(f, x0, y0, xf, h):
    """Integra y' = f(x, y) desde x0 hasta xf con paso h.
    Devuelve los arreglos x, y con todos los nodos."""
    if h <= 0 or xf <= x0:
        raise ValueError("se requiere h > 0 y xf > x0")
    n = round((xf - x0) / h)          # número de pasos
    if abs(x0 + n * h - xf) > 1e-9:
        raise ValueError("(xf - x0) debe ser múltiplo de h")
    x = x0 + h * np.arange(n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        y[i + 1] = y[i] + f(x[i], y[i]) * h   # pendiente al inicio del intervalo
    return x, y


# Ejemplo 25.1: polinomio
f = lambda x, y: -2 * x**3 + 12 * x**2 - 20 * x + 8.5
exacta = lambda x: -0.5 * x**4 + 4 * x**3 - 10 * x**2 + 8.5 * x + 1
x, y = euler(f, 0, 1, 4, 0.5)
print("Ejemplo 25.1 (h = 0.5)")
print("  x    verdadero    Euler    et global (%)")
for xi, yi in zip(x, y):
    yv = exacta(xi)
    print(f"{xi:4.1f}  {yv:9.5f}  {yi:9.5f}  {(yv - yi) / yv * 100:8.1f}")

# Ejemplo 1.2: paracaidista, dv/dt = g - (c/m) v
g, m, c = 9.81, 68.1, 12.5
t, v = euler(lambda t, v: g - c / m * v, 0, 0, 12, 2)
print("\nEjemplo 1.2 (h = 2 s)")
print("  t     v Euler   v exacta (m/s)")
for ti, vi in zip(t, v):
    print(f"{ti:4.0f}  {vi:8.2f}  {g * m / c * (1 - np.exp(-c / m * ti)):8.2f}")
''')
assert "5.87500" in out and "19.62" in out and "32.04" in out
ej("Chapra 25.11 y 25.12",
r"""
Escriba en Python una función \texttt{euler(f, x0, y0, xf, h)} que integre $y'=f(x,y)$ con el método de Euler desde $x_0$ hasta $x_f$ y devuelva los nodos y las aproximaciones. Documente el programa con comentarios y valide los datos de entrada ($h>0$ y $x_f-x_0$ múltiplo de $h$). Pruébela con:

a) $y'=-2x^3+12x^2-20x+8.5$, $y(0)=1$, de $x=0$ a $4$ con $h=0.5$; la solución exacta es $y=-0.5x^4+4x^3-10x^2+8.5x+1$. Muestre el error relativo porcentual en cada nodo.

b) La velocidad de un paracaidista, $\dfrac{dv}{dt}=g-\dfrac cmv$, con $g=9.81$ m/s$^2$, $m=68.1$ kg, $c=12.5$ kg/s y $v(0)=0$, de $t=0$ a $12$ s con $h=2$ s. Compare con $v=\dfrac{gm}{c}\left(1-e^{-ct/m}\right)$.
""", CH + "problemas 25.11 y 25.12, p. 584 (datos de los ejemplos 25.1, p. 553, y 1.1--1.2, pp. 11--13).",
codigo("U6-euler.py") + salida("U6-euler.py") + r"""
Los valores coinciden con los del libro (tabla 25.1: $y(0.5)=5.25$, $y(1)=5.875$; ejemplo 1.2: $v(2)=19.62$ y $v(4)=32.04$ m/s). En a) los errores globales son grandes porque $h=0.5$ es grande para un polinomio de cuarto grado; en b) Euler sobrestima la velocidad, porque usa la aceleración del inicio de cada intervalo, que es la mayor.
""")

# 19. Chapra 25.13
out = programa("U6-heun-iterado.py", r'''
# Método de Heun con corrector iterativo (Chapra, sección 25.2.1; problema 25.13)
import numpy as np


def heun(f, x0, y0, xf, h, iter_max=1, es=0.0):
    """Heun: predictor de Euler y corrector trapecial.
    iter_max: número máximo de aplicaciones del corrector.
    es: tolerancia (%) para detener las iteraciones del corrector (0 = no usarla)."""
    n = round((xf - x0) / h)
    x = x0 + h * np.arange(n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        k1 = f(x[i], y[i])
        y_nuevo = y[i] + k1 * h                     # predictor
        for _ in range(iter_max):                   # corrector
            y_ant = y_nuevo
            y_nuevo = y[i] + (k1 + f(x[i + 1], y_ant)) / 2 * h
            if es > 0 and abs((y_nuevo - y_ant) / y_nuevo) * 100 <= es:
                break
        y[i + 1] = y_nuevo
    return x, y


f = lambda x, y: 4 * np.exp(0.8 * x) - 0.5 * y
exacta = lambda x: 4 / 1.3 * (np.exp(0.8 * x) - np.exp(-0.5 * x)) + 2 * np.exp(-0.5 * x)
x, y1 = heun(f, 0, 2, 4, 1, iter_max=1)
_, y15 = heun(f, 0, 2, 4, 1, iter_max=15)
print("Tabla 25.2: y' = 4 e^(0.8x) - 0.5 y, y(0) = 2, h = 1")
print(" x   verdadero    Heun 1 iter  |et|%    Heun 15 iter  |et|%")
for xi, a, b in zip(x, y1, y15):
    yv = exacta(xi)
    print(f"{xi:2.0f}  {yv:11.7f}  {a:11.7f}  {abs((yv - a) / yv) * 100:5.2f}"
          f"  {b:11.7f}  {abs((yv - b) / yv) * 100:5.2f}")
''')
for v in ["6.7010819", "16.3197819", "37.1992489", "83.337767", "6.3608655", "15.3022367", "34.7432761", "77.7350962"]:
    assert v in out, v
ej("Chapra 25.13",
r"""
Escriba en Python una función para el método de Heun con corrector iterativo: \texttt{heun(f, x0, y0, xf, h, iter\_max, es)}, donde \texttt{iter\_max} es el número máximo de aplicaciones del corrector y \texttt{es} una tolerancia opcional (en \%) para el error aproximado del corrector. Pruébela con
\[
y'=4e^{0.8x}-0.5y,\qquad y(0)=2,\qquad 0\le x\le4,\qquad h=1,
\]
usando 1 y 15 iteraciones del corrector, y compare con la solución exacta $y=\frac{4}{1.3}\left(e^{0.8x}-e^{-0.5x}\right)+2e^{-0.5x}$ mediante el error relativo porcentual.
""", CH + "problema 25.13, p. 584 (tabla 25.2 del ejemplo 25.5, p. 562).",
codigo("U6-heun-iterado.py") + salida("U6-heun-iterado.py") + r"""
Los resultados coinciden con la tabla 25.2 del libro (solo difiere la última cifra de $y(4)$ con una iteración: $83.3377673$ frente a $83.3377674$, por redondeo). Con una iteración el error crece hasta cerca de 10~\%; con 15 iteraciones baja a unos 3~\%, pero no desaparece: el corrector converge a la solución de la ecuación implícita del trapecio, que conserva un error de truncamiento de orden $h^2$. Con $h=1$ ese error todavía es apreciable.
""")

# 20. Burden 5.2 16 (circuito RLC en paralelo)
out = programa("U6-rlc-paralelo.py", r'''
# Corriente en un circuito RLC en paralelo con Euler (Burden y Faires, 5.2, ejercicio 16)
#   di/dt = C E''(t) + E'(t)/R + E(t)/L,   i(0) = 0
import numpy as np
from scipy.integrate import quad

C, R, L = 0.3, 1.4, 1.7
a = 0.06 * np.pi
E = lambda t: np.exp(-a * t) * np.sin(2 * t - np.pi)
dE = lambda t: np.exp(-a * t) * (2 * np.cos(2 * t - np.pi) - a * np.sin(2 * t - np.pi))
d2E = lambda t: np.exp(-a * t) * ((a**2 - 4) * np.sin(2 * t - np.pi) - 4 * a * np.cos(2 * t - np.pi))
f = lambda t, i: C * d2E(t) + dE(t) / R + E(t) / L      # no depende de i

h, n = 0.1, 100
t = h * np.arange(n + 1)
i = np.zeros(n + 1)
for k in range(n):
    i[k + 1] = i[k] + h * f(t[k], i[k])                  # Euler

# Solución exacta: se integra di/dt de 0 a t
exacta = lambda s: C * (dE(s) - dE(0)) + (E(s) - E(0)) / R + quad(E, 0, s)[0] / L
print("  t     i Euler    i exacta   error")
for k in range(0, n + 1, 10):
    ie = exacta(t[k])
    print(f"{t[k]:4.1f}  {i[k]:9.5f}  {ie:9.5f}  {i[k] - ie:8.5f}")
err = max(abs(i[k] - exacta(t[k])) for k in range(n + 1))
print(f"Máximo |error| en los 101 nodos: {err:.5f}")
''')
ej("Burden 5.2 16",
r"""
En un circuito con resistencia $R$, inductancia $L$ y capacitancia $C$ en paralelo, alimentado con un voltaje $E(t)$, la corriente $i$ cumple
\[
\frac{di}{dt}=C\frac{d^2E}{dt^2}+\frac1R\frac{dE}{dt}+\frac1LE .
\]
Suponga $C=0.3$ F, $R=1.4\ \Omega$, $L=1.7$ H y $E(t)=e^{-0.06\pi t}\sin(2t-\pi)$. Si $i(0)=0$, escriba un programa en Python que use el método de Euler para hallar la corriente en $t=0.1j$, $j=0,1,\dots,100$. Muestre los valores en $t=0,1,2,\dots,10$ s. Como el lado derecho no depende de $i$, la solución exacta se obtiene integrando: compárela con la de Euler.
""", BU + "ejercicio 16 del conjunto 5.2, pp. 275--276.",
r"""
Derivadas del voltaje (con $a=0.06\pi$ y $\theta=2t-\pi$): $E'=e^{-at}(2\cos\theta-a\sin\theta)$ y $E''=e^{-at}\left[(a^2-4)\sin\theta-4a\cos\theta\right]$.
""" + codigo("U6-rlc-paralelo.py") + salida("U6-rlc-paralelo.py") + r"""
La corriente oscila con la frecuencia de la fuente (periodo $\pi$ s) y una amplitud que decae lentamente. Como $f$ solo depende de $t$, Euler es la regla del rectángulo izquierdo aplicada a $di/dt$; con $h=0.1$ el error llega a una décima de amperio (casi siempre negativo: Euler va «retrasado» respecto a la fuente). Como Euler es de primer orden, con $h=0.01$ el error máximo baja unas diez veces, a $0.012$ A.
""")

# 21. Chapra 25.17
out = programa("U6-tanque-euler.py", r'''
# Vaciado de un tanque cilíndrico con Euler (Chapra, problema 25.17)
#   dy/dt = -k sqrt(y),  k = 0.06,  y(0) = 3 m,  h = 0.5 min
import numpy as np

k, y0, h = 0.06, 3.0, 0.5
t, y = 0.0, y0
print("   t(min)    y(m)")
while y > 0:
    if t % 5 == 0:
        print(f"{t:8.1f}  {y:7.4f}")
    y_nuevo = y + h * (-k * np.sqrt(y))
    if y_nuevo <= 0:
        # interpolación lineal en el último paso para hallar y = 0
        t_vacio = t + h * y / (y - y_nuevo)
        break
    t, y = t + h, y_nuevo
print(f"Último nodo con agua: t = {t:.1f} min, y = {y:.5f} m")
print(f"Tiempo de vaciado con Euler: {t_vacio:.2f} min")
print(f"Tiempo exacto 2*sqrt(y0)/k: {2 * np.sqrt(y0) / k:.2f} min")
''')
ej("Chapra 25.17",
r"""
Si se drena el agua de un tanque cilíndrico vertical abriendo una válvula en la base, el nivel baja según
\[
\frac{dy}{dt}=-k\sqrt y,
\]
donde $y$ es la profundidad del agua (m), $t$ el tiempo (min) y $k$ una constante que depende de la forma del orificio y de las áreas del tanque y del orificio. Si $k=0.06$ y el nivel inicial es de 3 m, escriba un programa en Python que use el método de Euler con un paso de 0.5 min para determinar cuánto tarda en vaciarse el tanque. Compare con la solución analítica.
""", CH + "problema 25.17, p. 585 (en el libro se pide una hoja de Excel).",
codigo("U6-tanque-euler.py") + salida("U6-tanque-euler.py") + r"""
Solución analítica: $\dfrac{dy}{\sqrt y}=-k\,dt\Rightarrow2\sqrt y=2\sqrt{y_0}-kt$, así que $y=\left(\sqrt{y_0}-\frac{kt}{2}\right)^2$ y el tanque se vacía en $t=2\sqrt{y_0}/k=57.74$ min. Euler da un tiempo un poco menor, porque usa en cada paso la pendiente del inicio, que es la de mayor magnitud (la velocidad de descenso disminuye a medida que baja el nivel). Cerca de $y=0$ la función $\sqrt y$ no es derivable, así que el último paso se trata con interpolación.
""")
assert "57.74" in out

# 22. Chapra 28.4
out = programa("U6-reactor-heun.py", r'''
# Reactor completamente mezclado con entrada variable (Chapra, problema 28.4)
#   V dc/dt = Q (c_ent - c),   c_ent = cb (1 - e^(-0.12 t))
import numpy as np

cb, Q, V, c0 = 40.0, 6.0, 100.0, 20.0
c_ent = lambda t: cb * (1 - np.exp(-0.12 * t))
f = lambda t, c: Q / V * (c_ent(t) - c)


def heun(f, t0, y0, tf, h):
    n = round((tf - t0) / h)
    t = t0 + h * np.arange(n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i + 1], y[i] + k1 * h)
        y[i + 1] = y[i] + (k1 + k2) / 2 * h
    return t, y


t, c = heun(f, 0, c0, 100, 2)
# Solución exacta (ecuación lineal de primer orden), con a = Q/V
a, b = Q / V, 0.12
exacta = lambda t: cb + (c0 - cb) * np.exp(-a * t) + cb * a / (b - a) * (np.exp(-b * t) - np.exp(-a * t))
print("  t(min)  c_ent    c Heun   c exacta  (mg/m3)")
for i in range(0, len(t), 5):
    print(f"{t[i]:6.0f}  {c_ent(t[i]):7.3f}  {c[i]:7.3f}  {exacta(t[i]):7.3f}")
print(f"Mínimo de c (Heun): {c.min():.3f} mg/m3 en t = {t[c.argmin()]:.0f} min")
print(f"Máximo |error| de Heun: {np.max(abs(c - exacta(t))):.4f} mg/m3")
''')
ej("Chapra 28.4",
r"""
La concentración $c$ (mg/m$^3$) de una sustancia conservativa (que no reacciona) en un reactor completamente mezclado cumple
\[
V\frac{dc}{dt}=Q\left(c_{\text{ent}}-c\right),
\]
donde la concentración de entrada varía como $c_{\text{ent}}=c_b\left(1-e^{-0.12t}\right)$. Con $c_b=40$ mg/m$^3$, $Q=6$ m$^3$/min, $V=100$ m$^3$ y $c(0)=20$ mg/m$^3$, escriba un programa en Python que use el método de Heun sin iteración con $h=2$ min para calcular $c$ de $t=0$ a $100$ min. Muestre la tabla de $c_{\text{ent}}$ y $c$ cada 10 min y explique la forma de la curva.
""", CH + "problema 28.4, p. 643.",
codigo("U6-reactor-heun.py") + salida("U6-reactor-heun.py") + r"""
La solución exacta se obtuvo como la de una ecuación lineal de primer orden $c'+ac=a\,c_{\text{ent}}$ con $a=Q/V=0.06$ min$^{-1}$, y solo se usa para verificar. Al principio la entrada está casi limpia ($c_{\text{ent}}<c$), así que la concentración del reactor baja hasta un mínimo; después la entrada supera a $c$ y la concentración sube hacia $c_b=40$ mg/m$^3$, con un retraso que depende del tiempo de residencia $V/Q\approx16.7$ min. El error de Heun con $h=2$ min es de centésimas de mg/m$^3$.
""")

# ================================================================== APLICACIÓN
def cruce(t, y, nivel):
    """Primer instante (interpolación lineal) en que y cruza 'nivel'."""
    for i in range(len(t) - 1):
        if (y[i] - nivel) * (y[i + 1] - nivel) <= 0:
            return t[i] + (nivel - y[i]) * (t[i + 1] - t[i]) / (y[i + 1] - y[i]), i
    return None, None

# 23. Chapra 28.42
k23 = .25; f23 = lambda t, T: -k23 * (T - 20)
t23, E23 = euler(f23, 0, 90., 8, .5); _, H23 = heun(f23, 0, 90., 8, .5)
tE23, iE = cruce(t23, E23, 40); tH23, iH = cruce(t23, H23, 40); tx23 = np.log(70 / 20) / k23
rE, rH = 1 - k23 * .5, 1 - k23 * .5 + (k23 * .5) ** 2 / 2
assert np.allclose(E23, 20 + 70 * rE ** np.arange(len(t23))) and np.allclose(H23, 20 + 70 * rH ** np.arange(len(t23)))
ej("Chapra 28.42",
r"""
La tasa de enfriamiento de un cuerpo se expresa como
\[
\frac{dT}{dt}=-k\left(T-T_a\right),
\]
donde $T$ es la temperatura del cuerpo (°C), $T_a$ la del medio (°C) y $k$ una constante (min$^{-1}$). Una bola de metal calentada a 90 °C se sumerge en agua que se mantiene a $T_a=20$ °C, con $k=0.25$ min$^{-1}$.

a) Use el método de Euler y el método de Heun sin iteración, con $h=0.5$ min, para calcular la temperatura hasta $t=8$ min. Muestre los dos primeros pasos de cada método.

b) Con cada método, estime (con interpolación lineal entre nodos) el tiempo que tarda la bola en enfriarse a 40 °C y compárelo con el valor exacto.
""", CH + "problema 28.42, p. 650.",
r"""
a) Euler: $T_1=90+0.5(-0.25)(70)=81.25$; $T_2=81.25+0.5(-0.25)(61.25)=""" + num(E23[2], 4) + r"""$.

Heun: $k_1=-0.25(70)=-17.5$, $T^0_1=90-8.75=81.25$, $k_2=-0.25(61.25)=-15.3125$, $T_1=90+\frac{-17.5-15.3125}{2}(0.5)=""" + num(H23[1], 4) + r"""$; del mismo modo $T_2=""" + num(H23[2], 4) + r"""$.

En general, $T_i-20=70\,r^i$, con $r=1-kh=""" + num(rE, 4) + r"""$ en Euler y $r=1-kh+\frac{(kh)^2}{2}=""" + num(rH, 7) + r"""$ en Heun (exacto: $e^{-kh}=""" + num(np.exp(-k23 * .5), 7) + r"""$).
""" + tabla_err(t23[::2], [("Euler", E23[::2]), ("Heun", H23[::2])], 20 + 70 * np.exp(-k23 * t23[::2]), d=4) + r"""
b) Exacto: $20+70e^{-0.25t}=40\Rightarrow t=4\ln3.5=""" + num(tx23, 4) + r"""$ min.

Euler: $T(""" + num(t23[iE], 1) + ")=" + num(E23[iE], 4) + r"$ y $T(" + num(t23[iE + 1], 1) + ")=" + num(E23[iE + 1], 4) + r"$; interpolando, $t\approx" + num(tE23, 3) + r"""$ min.

Heun: $T(""" + num(t23[iH], 1) + ")=" + num(H23[iH], 4) + r"$ y $T(" + num(t23[iH + 1], 1) + ")=" + num(H23[iH + 1], 4) + r"$; interpolando, $t\approx" + num(tH23, 3) + r"""$ min.

Euler subestima el tiempo de enfriamiento (enfría «demasiado rápido», porque usa la pendiente del inicio de cada intervalo, que es la mayor); Heun da un resultado muy cercano al exacto.
""")

# 24. Chapra 28.37 y 28.38
a24 = 1.5; f24 = lambda t, i: -a24 * i; g24 = lambda t, i: -a24 * (i - i ** 3)
i24 = lambda t: .5 * np.exp(-a24 * t); j24 = lambda t: 1 / np.sqrt(1 + 3 * np.exp(2 * a24 * t))
t24, E24 = euler(f24, 0, .5, 2, .25); _, H24 = heun(f24, 0, .5, 2, .25); _, N24 = heun(g24, 0, .5, 2, .25)
comprobar(g24, 0, .5, t24, j24(t24))
ej("Chapra 28.37 y 28.38",
r"""
En un circuito RL sencillo, la ley de voltajes de Kirchhoff exige (si se cumple la ley de Ohm)
\[
L\frac{di}{dt}+Ri=0 .
\]
a) Con $L=1$ H, $R=1.5\ \Omega$ e $i(0)=0.5$ A, resuelva analíticamente y con los métodos de Euler y de Heun sin iteración con $h=0.25$ s, de $t=0$ a $2$ s. ¿Para qué valores de $h$ es estable Euler en este circuito?

b) Las resistencias reales no siempre siguen la ley de Ohm. Suponga que la caída de voltaje es no lineal, de modo que
\[
L\frac{di}{dt}+R\left[\frac iI-\left(\frac iI\right)^3\right]=0,
\]
con $I=1$ A y los mismos datos. Resuelva con Heun ($h=0.25$ s) y compare con la solución exacta $i=\left[1+\left(\dfrac{1}{i_0^2}-1\right)e^{2Rt/L}\right]^{-1/2}$. Compare la corriente con la del caso lineal.
""", CH + "problemas 28.37 y 28.38, pp. 649--650 (se fijaron los métodos y el paso).",
r"""
a) $\dfrac{di}{dt}=-\dfrac RLi=-1.5i\Rightarrow i=0.5e^{-1.5t}$.

Euler: $i_{k+1}=(1-1.5h)i_k=0.625\,i_k$. \ Heun: $i_{k+1}=\left(1-1.5h+\frac{(1.5h)^2}{2}\right)i_k=""" + num(1 - .375 + .375 ** 2 / 2, 6) + r"""\,i_k$ (exacto: $e^{-0.375}=""" + num(np.exp(-.375), 6) + r"""$).
""" + tabla_err(t24, [("Euler", E24), ("Heun", H24)], i24(t24)) + r"""
Euler es estable si $|1-hR/L|<1$, es decir, $h<2L/R=1.333$ s (y no oscila si $h<L/R=0.667$ s).

b) $\dfrac{di}{dt}=-1.5\left(i-i^3\right)$. Primer paso de Heun:""" + pasos_heun(g24, 0, .5, .25, 1, ny="i") +
tabla([("t", t24), (r"i\ \text{Heun}", N24), (r"i\ \text{exacta}", j24(t24)), (r"|E|", [sig(abs(a - b), 3) for a, b in zip(N24, j24(t24))]), (r"i\ \text{lineal}", i24(t24))]) + r"""
La resistencia no lineal ofrece una caída menor que $Ri$ (porque se resta $i^3$), así que la corriente se extingue más despacio que en el caso lineal; para corrientes pequeñas, $i^3\ll i$ y las dos soluciones tienden a decaer como $e^{-1.5t}$. La solución exacta se obtiene con la sustitución $u=i^{-2}$, que convierte la ecuación (de Bernoulli) en $u'=3(u-1)$.
""")

# 25. Chapra 28.22
G25 = .075; r25 = 1 + G25 * .5 + (G25 * .5) ** 2 / 2
t25, p25 = heun(lambda t, p: G25 * p, 0, 6000., 20, .5)
assert abs(p25[-1] - 6000 * r25 ** 40) < 1e-6
ej("Chapra 28.22",
r"""
Uno de los modelos más simples de crecimiento de una población supone que la tasa de cambio de la población $p$ es proporcional a la población:
\[
\frac{dp}{dt}=Gp,
\]
donde $G$ es la tasa de crecimiento (anual). En $t=0$ una isla tiene 6000 habitantes. Si $G=0.075$ por año:

a) Use el método de Heun sin iteración con $h=0.5$ años para predecir la población en $t=20$ años. (Sugerencia: muestre que cada paso multiplica la población por un factor constante.)

b) Si se grafica $\ln p$ contra $t$, ¿qué pendiente tiene la recta que forman los resultados de Heun? Compárela con $G$ y con la solución exacta.
""", CH + "problema 28.22, p. 646.",
r"""
a) $k_1=Gp_i$, $p^0_{i+1}=p_i(1+Gh)$, $k_2=Gp_i(1+Gh)$, así que
\[
p_{i+1}=p_i+\frac h2\left[Gp_i+Gp_i(1+Gh)\right]=p_i\left(1+Gh+\frac{(Gh)^2}{2}\right)=""" + num(r25, 9) + r"""\,p_i .
\]
Con 40 pasos: $p(20)\approx6000(""" + num(r25, 9) + r""")^{40}=""" + num(p25[-1], 1) + r"""$ habitantes. Exacta: $6000e^{0.075(20)}=6000e^{1.5}=""" + num(6000 * np.exp(1.5), 1) + r"""$; error relativo """ + num(et(p25[-1], 6000 * np.exp(1.5)), 4) + r"""~\%.
\[
\begin{array}{c|ccccc} t\ (\text{años}) & 0 & 5 & 10 & 15 & 20\\ \hline p\ \text{Heun} & """ + " & ".join(num(v, 1) for v in p25[::10]) + r"""\\ p\ \text{exacta} & """ + " & ".join(num(6000 * np.exp(G25 * t), 1) for t in t25[::10]) + r"""\end{array}
\]
b) $\ln p_i=\ln6000+i\ln r$, así que en la gráfica semilogarítmica los puntos están exactamente sobre una recta de pendiente $\dfrac{\ln r}{h}=""" + num(np.log(r25) / .5, 7) + r"""$ por año, prácticamente igual a $G=0.075$ (la solución exacta, $\ln p=\ln6000+Gt$, es una recta de pendiente $G$). El crecimiento es exponencial: la población se duplica cada $\ln2/G\approx9.2$ años, sin ningún límite, lo cual no es realista a largo plazo.
""")

# 26. Chapra 28.23
Gp, pmax = 1e-5, 20000.; f26 = lambda t, p: Gp * (pmax - p) * p
y26 = lambda t: pmax / (1 + (pmax / 6000 - 1) * np.exp(-Gp * pmax * t))
t26, p26 = heun(f26, 0, 6000., 20, .5); comprobar(f26, 0, 6000., t26, y26(t26), tol=1e-6)
ej("Chapra 28.23",
r"""
El modelo de crecimiento exponencial falla cuando hay factores que inhiben el crecimiento (falta de alimento, de espacio, contaminación). En ese caso se supone que la tasa de crecimiento disminuye con la población, $G=G'(p_{\max}-p)$, y el modelo queda
\[
\frac{dp}{dt}=G'(p_{\max}-p)\,p,
\]
donde $G'$ es una tasa de crecimiento dependiente de la población (por persona-año) y $p_{\max}$ la población máxima sostenible. Para la isla del ejercicio anterior ($p(0)=6000$ habitantes), con $G'=10^{-5}$ por persona-año y $p_{\max}=20\,000$ habitantes:

a) Calcule a mano los dos primeros pasos del método de Heun sin iteración con $h=0.5$ años.

b) Use Python para predecir la población en $t=20$ años con el mismo método y compare con la solución exacta
\[
p(t)=\frac{p_{\max}}{1+\left(\dfrac{p_{\max}}{p_0}-1\right)e^{-G'p_{\max}t}} .
\]
c) Interprete la forma de la curva $p(t)$.
""", CH + "problema 28.23, pp. 646--647 (en el libro el valor $10^{-5}$ aparece asignado a $G$; corresponde a $G'$).",
r"a)" + pasos_heun(f26, 0, 6000., .5, 2, ny="p", d=2) + r"""
b)
\[
\begin{array}{c|ccccc} t\ (\text{años}) & 0 & 5 & 10 & 15 & 20\\ \hline p\ \text{Heun} & """ + " & ".join(num(v, 1) for v in p26[::10]) + r"""\\ p\ \text{exacta} & """ + " & ".join(num(v, 1) for v in y26(t26[::10])) + r"""\end{array}
\]
El error de Heun en $t=20$ es de """ + num(abs(p26[-1] - y26(20)), 1) + r""" habitantes.

c) La curva es una «S» (curva logística): al principio $p\ll p_{\max}$ y el crecimiento es casi exponencial con tasa $G'p_{\max}=0.2$ por año; la pendiente es máxima cuando $p=p_{\max}/2=10\,000$ (en $t=\ln\left(\frac{p_{\max}}{p_0}-1\right)/0.2=""" + num(np.log(pmax / 6000 - 1) / .2, 2) + r"""$ años), y después el crecimiento se frena y $p$ tiende a $20\,000$ habitantes, el estado estable.
""")

# 27. Chapra 28.45
g27, m27 = 9.81, 68.1
c27 = lambda t: 12.5 if t < 13 else 55.
f27 = lambda t, v: g27 - c27(t) / m27 * v
t27, v27 = heun(f27, 0, 0., 30, 2)
def v27ex(t):
    v13 = g27 * m27 / 12.5 * (1 - np.exp(-12.5 / m27 * 13))
    if t < 13: return g27 * m27 / 12.5 * (1 - np.exp(-12.5 / m27 * t))
    vt = g27 * m27 / 55; return vt + (v13 - vt) * np.exp(-55 / m27 * (t - 13))
ex27 = np.array([v27ex(t) for t in t27])
ej("Chapra 28.45",
r"""
Un paracaidista de 68.1 kg salta con velocidad inicial cero y cae con una fuerza de arrastre lineal, de modo que
\[
\frac{dv}{dt}=g-\frac cm\,v,\qquad g=9.81\ \text{m/s}^2,\qquad c=12.5\ \text{kg/s}.
\]
Después de caer durante 13 s abre el paracaídas; suponga que en ese instante el coeficiente de arrastre aumenta en forma instantánea a un valor constante de 55 kg/s. Calcule la velocidad del paracaidista de $t=0$ a $30$ s con el método de Heun sin iteración del corrector, con un tamaño de paso de 2 s. Compare con la solución exacta y comente el efecto del cambio brusco del coeficiente.
""", CH + "problema 28.45, p. 650 (datos de los ejemplos 1.1 y 1.2, pp. 11--13).",
r"""
Primeros pasos:""" + pasos_heun(f27, 0, 0., 2, 2, ny="v", d=4) + r"""
En el paso de $t=12$ a $t=14$ la pendiente inicial $k_1$ usa $c=12.5$ y la final $k_2$ usa $c=55$, porque el cambio ocurre dentro del intervalo.
""" + tabla_err(t27, [("Heun", v27)], ex27, d=3) + r"""
Solución exacta: para $t<13$, $v=\frac{gm}{c_1}\left(1-e^{-c_1t/m}\right)$; para $t\ge13$, $v=v_{t2}+\left(v(13)-v_{t2}\right)e^{-c_2(t-13)/m}$, con $v_{t2}=gm/c_2=""" + num(g27 * m27 / 55, 3) + r"""$ m/s y $v(13)=""" + num(v27ex(13), 3) + r"""$ m/s.

Antes de abrir el paracaídas Heun es bastante exacto (errores de algunas décimas de m/s). El paso que contiene la apertura promedia dos pendientes muy distintas y produce un error de unos """ + num(abs(v27 - ex27).max(), 0) + r""" m/s en $t=14$ s; después la velocidad decae hacia la nueva velocidad terminal de unos 12 m/s y el error se amortigua. Para seguir mejor el cambio brusco conviene que un nodo coincida con $t=13$ s (o usar un paso menor cerca de ese instante).
""")

# 28. Burden 5.2 17
rb28 = .1 * .02; t28, p28 = euler(lambda t, p: rb28 * (1 - p), 0, .01, 50, 1.)
pex28 = 1 - .99 * np.exp(-rb28 * 50)
assert abs(p28[-1] - (1 - .99 * (1 - rb28) ** 50)) < 1e-12
ej("Burden 5.2 17",
r"""
En un modelo de la producción de inconformistas en una sociedad, $x(t)$ es la población total y $x_n(t)$ el número de inconformistas en el año $t$. Si todos los hijos de dos inconformistas son inconformistas, una proporción fija $r$ de los demás hijos también lo es, las tasas de natalidad y mortalidad son las constantes $b$ y $d$ y las parejas se forman al azar, se tiene
\[
\frac{dx}{dt}=(b-d)x,\qquad \frac{dx_n}{dt}=(b-d)x_n+rb\,(x-x_n).
\]
a) Si $p(t)=x_n(t)/x(t)$ es la proporción de inconformistas, demuestre que $\dfrac{dp}{dt}=rb\,(1-p)$.

b) Con $p(0)=0.01$, $b=0.02$, $d=0.015$ y $r=0.1$, aproxime $p(t)$ de $t=0$ a $t=50$ años con el método de Euler y $h=1$ año.

c) Resuelva exactamente la ecuación de a) y compare con b) en $t=50$.
""", BU + "ejercicio 17 del conjunto 5.2, p. 276.",
r"""
a) Por la regla del cociente:
\[
\frac{dp}{dt}=\frac{x_n'x-x_nx'}{x^2}=\frac{\left[(b-d)x_n+rb(x-x_n)\right]x-x_n(b-d)x}{x^2}=rb\,\frac{x-x_n}{x}=rb\,(1-p).
\]
b) $rb=0.002$. Euler: $p_{i+1}=p_i+0.002(1-p_i)$, es decir, $1-p_{i+1}=0.998\,(1-p_i)$. Entonces $1-p_i=0.99(0.998)^i$:
\[
p_1=0.01198,\quad p_2=""" + num(p28[2], 6) + r""",\quad\dots,\quad p_{50}=1-0.99(0.998)^{50}=""" + num(p28[-1], 6) + r""".
\]
c) $\dfrac{dp}{1-p}=rb\,dt\Rightarrow1-p=(1-p_0)e^{-rbt}$, así que $p(t)=1-0.99e^{-0.002t}$ y $p(50)=1-0.99e^{-0.1}=""" + num(pex28, 6) + r"""$.

Error de Euler: $""" + sig(abs(p28[-1] - pex28), 3) + r"""$. Es muy pequeño porque la solución es casi lineal en 50 años ($rb\,t=0.1$). Note que $d$ no interviene en $p$: la proporción no depende del crecimiento de la población, y a largo plazo $p\to1$ (toda la sociedad sería inconformista).
""")

# 29. Chapra 28.3
V29, F29, Q29, k29 = 12., 175., 1., .15
f29 = lambda t, c: (F29 - Q29 * c - k29 * V29 * c ** 2) / V29
cs29 = (-Q29 + math.sqrt(Q29 ** 2 + 4 * k29 * V29 * F29)) / (2 * k29 * V29)
t29, c29 = pm(f29, 0, 0., 10, .5); ref29 = referencia(f29, 0, 0., t29)
ej("Chapra 28.3",
r"""
Un balance de masa para un producto químico completamente mezclado en un reactor se escribe así:
\[
V\frac{dc}{dt}=F-Qc-kVc^2,
\]
donde $V=12$ m$^3$ es el volumen, $c$ la concentración (g/m$^3$), $F=175$ g/min la tasa de alimentación, $Q=1$ m$^3$/min el caudal y $k=0.15$ m$^3$/(g$\cdot$min) la constante de una reacción de segundo orden. Si $c(0)=0$:

a) Calcule a mano los dos primeros pasos del método del punto medio con $h=0.5$ min.

b) Use Python para resolver la ecuación con el mismo método hasta que la concentración alcance un nivel estable. Presente $c$ cada minuto.

c) Calcule analíticamente la concentración de estado estable y compárela con b).
""", CH + "problema 28.3, p. 643 (sin la pregunta adicional).",
r"a)" + pasos_pm(f29, 0, 0., .5, 2, ny="c", d=4) + r"""
b)
""" + tabla([("t\\ (\\text{min})", t29[::2]), (r"c\ \text{punto medio}", c29[::2]), (r"c\ \text{referencia}", ref29[::2])], d=4) + r"""
(la referencia se calculó con \texttt{solve\_ivp} con tolerancias de $10^{-12}$). Después de unos 3 minutos la concentración ya no cambia en las primeras cifras.

c) En estado estable $dc/dt=0$: $kVc^2+Qc-F=0\Rightarrow1.8c^2+c-175=0$, cuya raíz positiva es
\[
c=\frac{-1+\sqrt{1+4(1.8)(175)}}{2(1.8)}=""" + num(cs29, 4) + r"""\ \text{g/m}^3 ,
\]
al que tiende b). La otra raíz es negativa y no tiene sentido físico. Cerca del estado estable, $f(c)\approx\lambda(c-c_s)$ con $\lambda=-(Q+2kVc_s)/V=""" + num(-(Q29 + 2 * k29 * V29 * cs29) / V29, 3) + r"""$ min$^{-1}$: la solución exacta se acerca a $c_s$ como $e^{\lambda t}$ (factor $e^{\lambda h}=""" + num(np.exp(-(Q29 + 2 * k29 * V29 * cs29) / V29 * .5), 3) + r"""$ por paso), mientras que el punto medio multiplica la diferencia por $1+\lambda h+(\lambda h)^2/2=""" + num(1 + (-(Q29 + 2 * k29 * V29 * cs29) / V29 * .5) + (-(Q29 + 2 * k29 * V29 * cs29) / V29 * .5) ** 2 / 2, 3) + r"""$. Por eso, con $h=0.5$, el método llega al estado estable más despacio: en $t=10$ min todavía le faltan unas """ + num(abs(c29[-1] - cs29) * 1e4, 0) + r""" diezmilésimas.
""")
assert 1e-5 < abs(c29[-1] - cs29) < 1e-3

# ------------------------------------------------------------------ SALIDA
if __name__ == "__main__":
    escribir(EJ, BANCO, "eul", "EDO: métodos de Euler, Heun y punto medio",
             {"basico": [1, 2, 3, 4, 5, 6], "intermedio": [7, 8, 9, 10, 11, 12],
              "avanzado": [13, 14, 15, 16, 17], "codigo": [18, 19, 20, 21, 22],
              "aplicacion": [23, 24, 25, 26, 27, 28, 29]}, "gen_euler_heun.py")
    print(len(EJ), "ejercicios")
