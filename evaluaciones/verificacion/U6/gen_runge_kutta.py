"""Genera bancos/U6-runge-kutta (ejercicios.tex y niveles.tex) y ejecuta los programas de codigo/.
Ejecutar: python3 verificacion/U6/gen_runge_kutta.py
Todas las cifras se calculan aquí con NumPy; las soluciones analíticas se comprueban con
scipy.integrate.solve_ivp (tolerancias de 1e-12)."""
import math
import os
import numpy as np
from scipy.optimize import brentq
from lib6 import *

BANCO = "U6-runge-kutta"
CARPETA = f"{RAIZ}/bancos/{BANCO}/codigo"
EJ = []
def ej(com, enun, fuente, sol):
    EJ.append((com, enun.strip(), fuente, sol.strip()))
def codigo(f):
    return r"\VerbatimInput[fontsize=\small,frame=single]{\RaizBanco bancos/" + BANCO + "/codigo/" + f + "}"
def salida(f):
    return r"\VerbatimInput[fontsize=\small,frame=lines,label=Salida]{\RaizBanco bancos/" + BANCO + "/codigo/" + f.replace(".py", "-salida.txt") + "}"
def comprobar(f, t0, y0, t, yex, tol=1e-8):
    r = referencia(f, t0, y0, np.asarray(t, float))
    assert np.allclose(r, yex, rtol=tol, atol=tol), (r, yex)

RK4 = r"""\[
\begin{aligned}
k_1&=f(t_i,y_i), & k_2&=f\!\left(t_i+\tfrac h2,\ y_i+\tfrac h2k_1\right),\\
k_3&=f\!\left(t_i+\tfrac h2,\ y_i+\tfrac h2k_2\right), & k_4&=f(t_i+h,\ y_i+hk_3),\\
y_{i+1}&=y_i+\tfrac h6\left(k_1+2k_2+2k_3+k_4\right)
\end{aligned}
\]"""
def vv(a, d=6):
    return "(" + ",\\ ".join(num(x, d) for x in a) + ")"

# ================================================================== BÁSICO
# 1. Burden 5.4 13a y 13b
f1a = lambda t, y: t * np.exp(3 * t) - 2 * y
y1a = lambda t: t * np.exp(3 * t) / 5 - np.exp(3 * t) / 25 + np.exp(-2 * t) / 25
f1b = lambda t, y: 1 + (t - y) ** 2; y1b = lambda t: t + 1 / (1 - t)
t1a, w1a = rk4(f1a, 0, 0., 1, .5); t1b, w1b = rk4(f1b, 2, 1., 3, .5)
comprobar(f1a, 0, 0., t1a, y1a(t1a)); comprobar(f1b, 2, 1., t1b, y1b(t1b))
ej("Burden 5.4 13a y 13b",
r"""
Use el método de Runge-Kutta de cuarto orden (RK4) para aproximar la solución de cada problema y compare con los valores exactos:
""" + RK4 + r"""
a) $y'=te^{3t}-2y$, \ $0\le t\le1$, \ $y(0)=0$, con $h=0.5$. \ Exacta: $y=\frac15te^{3t}-\frac1{25}e^{3t}+\frac1{25}e^{-2t}$.

b) $y'=1+(t-y)^2$, \ $2\le t\le3$, \ $y(2)=1$, con $h=0.5$. \ Exacta: $y=t+\dfrac1{1-t}$.
""", BU + "ejercicio 13 (a y b) del conjunto 5.4, p. 292 (problemas del ejercicio 1, p. 291).",
"a)" + pasos_rk4(f1a, 0, 0., .5, 2) + tabla_err(t1a, [("RK4", w1a)], y1a(t1a)) +
"\nb)" + pasos_rk4(f1b, 2, 1., .5, 2) + tabla_err(t1b, [("RK4", w1b)], y1b(t1b)) + r"""
Con solo dos pasos, RK4 da en a) un error mucho menor que Euler o Heun con el mismo $h$ (que se equivocan en más de 2 unidades en $t=1$), y en b) un error del orden de $10^{-5}$.
""")

# 2. Burden 5.4 14a y 14b
f2a = lambda t, y: np.exp(t - y); y2a = lambda t: np.log(np.exp(t) + np.e - 1)
f2b = lambda t, y: (1 + t) / (1 + y); y2b = lambda t: np.sqrt(t ** 2 + 2 * t + 6) - 1
t2a, w2a = rk4(f2a, 0, 1., 1, .5); t2b, w2b = rk4(f2b, 1, 2., 2, .5)
ej("Burden 5.4 14a y 14b",
r"""
Use el método de Runge-Kutta de cuarto orden para aproximar la solución de cada problema y calcule el error real:

a) $y'=e^{t-y}$, \ $0\le t\le1$, \ $y(0)=1$, con $h=0.5$. \ Exacta: $y=\ln\left(e^t+e-1\right)$.

b) $y'=\dfrac{1+t}{1+y}$, \ $1\le t\le2$, \ $y(1)=2$, con $h=0.5$. \ Exacta: $y=\sqrt{t^2+2t+6}-1$.
""", BU + "ejercicio 14 (a y b) del conjunto 5.4, p. 292 (problemas del ejercicio 2, p. 291).",
"a)" + pasos_rk4(f2a, 0, 1., .5, 2) + tabla_err(t2a, [("RK4", w2a)], y2a(t2a), d=7) +
"\nb)" + pasos_rk4(f2b, 1, 2., .5, 2) + tabla_err(t2b, [("RK4", w2b)], y2b(t2b), d=7) + r"""
Los errores son del orden de $10^{-5}$ o menos con solo dos pasos. Con Euler y el mismo paso los errores son de algunas centésimas.
""")

# 3. Chapra 25.1 d
f3 = lambda t, y: y * t ** 3 - 1.1 * y; y3 = lambda t: np.exp(t ** 4 / 4 - 1.1 * t)
t3, w3 = rk4(f3, 0, 1., 2, .5); _, e3 = euler(f3, 0, 1., 2, .5)
ej("Chapra 25.1 d",
r"""
Resuelva el problema
\[
\frac{dy}{dt}=yt^3-1.1y,\qquad y(0)=1,
\]
de $t=0$ a $2$ con el método de Runge-Kutta de cuarto orden y $h=0.5$. Compare con la solución analítica $y=e^{t^4/4-1.1t}$ y con el método de Euler con el mismo paso.
""", CH + "problema 25.1, inciso d), p. 584.",
pasos_rk4(f3, 0, 1., .5, 4) + tabla_err(t3, [("Euler", e3), ("RK4", w3)], y3(t3)) + r"""
Con el mismo paso, RK4 es mucho más exacto que Euler. En el último intervalo el error de RK4 aumenta porque la solución crece muy rápido (el exponente $t^4/4$ se dispara) y $h=0.5$ ya es grande; aun así es unas """ + num(abs(e3[-1] - y3(2)) / abs(w3[-1] - y3(2)), 0) + r""" veces menor que el de Euler.
""")

# 4. Chapra 25.2 d
f4 = lambda x, y: (1 + 4 * x) * np.sqrt(y); y4 = lambda x: (1 + x / 2 + x ** 2) ** 2
t4, r4 = ralston(f4, 0, 1., 1, .25); _, h4 = heun(f4, 0, 1., 1, .25)
ej("Chapra 25.2 d",
r"""
Resuelva el problema
\[
\frac{dy}{dx}=(1+4x)\sqrt y,\qquad y(0)=1,
\]
de $x=0$ a $1$ con $h=0.25$, usando el método de Ralston (RK de segundo orden con $a_2=2/3$):
\[
k_1=f(x_i,y_i),\qquad k_2=f\!\left(x_i+\tfrac34h,\ y_i+\tfrac34k_1h\right),\qquad y_{i+1}=y_i+\left(\tfrac13k_1+\tfrac23k_2\right)h .
\]
Compare con la solución exacta $y=\left(1+\frac x2+x^2\right)^2$ y con el método de Heun sin iteración, cuyos resultados son $y(0.25)=""" + num(h4[1], 6) + r"$, $y(0.5)=" + num(h4[2], 6) + r"$, $y(0.75)=" + num(h4[3], 6) + r"$ y $y(1)=" + num(h4[4], 6) + r"""$.
""", CH + "problema 25.2, inciso d), p. 584.",
pasos_ralston(f4, 0, 1., .25, 4, ny="y") + tabla_err(t4, [("Heun", h4), ("Ralston", r4)], y4(t4), nt="x") + r"""
Los dos métodos son de segundo orden y usan dos evaluaciones de $f$ por paso. Ralston eligió $a_2=2/3$ para minimizar una cota del error de truncamiento; en este problema su error en $x=1$ es """ + ("menor" if abs(r4[-1] - y4(1)) < abs(h4[-1] - y4(1)) else "mayor") + r""" que el de Heun.
""")

# 5. Chapra 25.4 (primer paso)
w5 = math.sqrt(8 - .09)
f5 = lambda x, u: np.array([u[1], -0.6 * u[1] - 8 * u[0]])
y5 = lambda x: np.exp(-.3 * x) * (4 * np.cos(w5 * x) + 1.2 / w5 * np.sin(w5 * x))
txt5, u5 = paso_rk4_sistema(f5, 0, [4., 0.], .5, ["y", "z"]); txte5, ue5 = paso_euler_sistema(f5, 0, [4., 0.], .5, ["y", "z"])
t5, U5 = rk4(f5, 0, np.array([4., 0.]), 5, .5)
assert abs(referencia(f5, 0, np.array([4., 0.]), np.array([0, .5]))[1, 0] - y5(.5)) < 1e-9
ej("Chapra 25.4 (primer paso)",
r"""
Considere el problema
\[
\frac{d^2y}{dx^2}+0.6\frac{dy}{dx}+8y=0,\qquad y(0)=4,\qquad y'(0)=0 .
\]
a) Escríbalo como un sistema de dos ecuaciones de primer orden, con $z=dy/dx$.

b) Calcule a mano el primer paso ($x=0$ a $x=0.5$) con el método de Euler y con el método de Runge-Kutta de cuarto orden, con $h=0.5$.

c) Compare con la solución exacta $y(0.5)$, donde $y=e^{-0.3x}\left(4\cos\omega x+\dfrac{1.2}{\omega}\sin\omega x\right)$, con $\omega=\sqrt{7.91}$.
""", CH + "problema 25.4, p. 584 (en el libro se pide resolver de $x=0$ a 5 con RK4; aquí se pide el primer paso).",
r"""
a) $\dfrac{dy}{dx}=z$, \quad $\dfrac{dz}{dx}=-0.6z-8y$, \quad $y(0)=4$, $z(0)=0$.

b) Euler:""" + txte5 + r"""RK4 (cada $\mathbf k$ tiene una componente para $y$ y otra para $z$):""" + txt5 + rf"""
c) Exacta: $\omega={num(w5,6)}$, $y(0.5)={num(y5(.5),6)}$. Error de RK4: {sig(abs(u5[0]-y5(.5)),3)}; error de Euler: {sig(abs(ue5[0]-y5(.5)),3)}.

Euler no mueve $y$ en el primer paso, porque la pendiente inicial es $z(0)=0$; RK4 usa pendientes dentro del intervalo y capta la caída de $y$. Si se continúa con RK4 hasta $x=5$ se obtiene una oscilación amortiguada (periodo $2\pi/\omega\approx{num(2*np.pi/w5,2)}$), con $y(5)={num(U5[-1,0],4)}$ frente a ${num(y5(5),4)}$ exacto: con $h=0.5$ RK4 sigue la forma, pero el paso es grande frente al periodo.
""")

# ================================================================== INTERMEDIO
# 6. Chapra 25.7
f6 = lambda x, u: np.array([-2 * u[0] + 5 * np.exp(-x), -u[0] * u[1] ** 2 / 2])
y6 = lambda x: 5 * np.exp(-x) - 3 * np.exp(-2 * x)
z6 = lambda x: 1 / (.25 + (5 * (1 - np.exp(-x)) - 1.5 * (1 - np.exp(-2 * x))) / 2)
t6, E6 = euler(f6, 0, np.array([2., 4.]), .4, .1); _, R6 = rk4(f6, 0, np.array([2., 4.]), .4, .1)
comprobar(f6, 0, np.array([2., 4.]), t6, np.column_stack([y6(t6), z6(t6)]))
ej("Chapra 25.7",
r"""
Use los métodos de a) Euler y b) Runge-Kutta de cuarto orden para resolver el sistema
\[
\frac{dy}{dx}=-2y+5e^{-x},\qquad \frac{dz}{dx}=-\frac{yz^2}{2},
\]
en el rango de $x=0$ a $0.4$, con un tamaño de paso de $0.1$, con $y(0)=2$ y $z(0)=4$. Muestre el primer paso de cada método.

c) Verifique que la solución exacta es $y=5e^{-x}-3e^{-2x}$ y $\dfrac1z=\dfrac14+\dfrac12\left[5\left(1-e^{-x}\right)-\dfrac32\left(1-e^{-2x}\right)\right]$, y compare.
""", CH + "problema 25.7, p. 584 (en el libro la primera ecuación aparece con $e^{-t}$; como la variable es $x$, se usa $e^{-x}$).",
r"a) Primer paso de Euler:" + paso_euler_sistema(f6, 0, [2., 4.], .1, ["y", "z"])[0] +
r"b) Primer paso de RK4:" + paso_rk4_sistema(f6, 0, [2., 4.], .1, ["y", "z"])[0] +
tabla([("x", t6), (r"y\ \text{Euler}", E6[:, 0]), (r"z\ \text{Euler}", E6[:, 1]), (r"y\ \text{RK4}", R6[:, 0]), (r"z\ \text{RK4}", R6[:, 1]), (r"y\ \text{exacta}", y6(t6)), (r"z\ \text{exacta}", z6(t6))]) + r"""
c) La primera ecuación es lineal: $y=5e^{-x}-3e^{-2x}$ cumple $y'=-5e^{-x}+6e^{-2x}=-2y+5e^{-x}$ y $y(0)=2$. En la segunda, con $u=1/z$: $u'=-z'/z^2=y/2$, así que $u=\frac14+\frac12\int_0^xy\,dx$, que es la expresión dada.

RK4 tiene errores menores que $10^{-5}$ en $y$ y de $5\times10^{-4}$ en $z$; Euler, de centésimas en $y$ y de décimas en $z$. Las ecuaciones están acopladas: el error de $y$ afecta a $z$.
""")

# 7. Burden 5.9 1a
f7 = lambda t, u: np.array([3 * u[0] + 2 * u[1] - (2 * t ** 2 + 1) * np.exp(2 * t), 4 * u[0] + u[1] + (t ** 2 + 2 * t - 4) * np.exp(2 * t)])
u7 = lambda t: np.column_stack([np.exp(5 * t) / 3 - np.exp(-t) / 3 + np.exp(2 * t), np.exp(5 * t) / 3 + 2 * np.exp(-t) / 3 + t ** 2 * np.exp(2 * t)])
t7, U7 = rk4(f7, 0, np.array([1., 1.]), 1, .2); comprobar(f7, 0, np.array([1., 1.]), t7, u7(t7), tol=1e-7)
X7 = u7(t7)
ej("Burden 5.9 1a",
r"""
Use el método de Runge-Kutta de cuarto orden para sistemas para aproximar la solución de
\[
\begin{aligned}
u_1'&=3u_1+2u_2-(2t^2+1)e^{2t}, & u_1(0)&=1,\\
u_2'&=4u_1+u_2+(t^2+2t-4)e^{2t}, & u_2(0)&=1,
\end{aligned}
\qquad 0\le t\le1,\quad h=0.2,
\]
y compare con la solución exacta $u_1=\frac13e^{5t}-\frac13e^{-t}+e^{2t}$, $u_2=\frac13e^{5t}+\frac23e^{-t}+t^2e^{2t}$. Muestre el primer paso.
""", BU + "ejercicio 1a del conjunto 5.9, p. 337.",
r"Primer paso:" + paso_rk4_sistema(f7, 0, [1., 1.], .2, ["u_1", "u_2"])[0] +
tabla([("t", t7), (r"u_1\ \text{RK4}", U7[:, 0]), (r"u_1\ \text{exacta}", X7[:, 0]), (r"|E_1|", [sig(v, 3) for v in abs(U7[:, 0] - X7[:, 0])]),
       (r"u_2\ \text{RK4}", U7[:, 1]), (r"u_2\ \text{exacta}", X7[:, 1]), (r"|E_2|", [sig(v, 3) for v in abs(U7[:, 1] - X7[:, 1])])], d=5) + r"""
El error relativo en $t=1$ es de """ + num(abs(U7[-1, 0] - X7[-1, 0]) / X7[-1, 0] * 100, 3) + r"""~\% en $u_1$. El error absoluto crece con $t$ porque la solución tiene el término $e^{5t}$, que crece muy rápido; con $h=0.2$, $5h=1$, y el paso ya no es pequeño frente a esa escala.
""")

# 8. Burden 5.9 3a
f8 = lambda t, u: np.array([u[1], 2 * u[1] - u[0] + t * np.exp(t) - t])
y8 = lambda t: t ** 3 * np.exp(t) / 6 - t * np.exp(t) + 2 * np.exp(t) - t - 2
t8, U8 = rk4(f8, 0, np.array([0., 0.]), 1, .1)
assert abs(referencia(f8, 0, np.array([0., 0.]), t8)[:, 0] - y8(t8)).max() < 1e-9
ej("Burden 5.9 3a",
r"""
Reduzca la ecuación de segundo orden
\[
y''-2y'+y=te^t-t,\qquad 0\le t\le1,\qquad y(0)=y'(0)=0,
\]
a un sistema de primer orden y aproxime su solución con el método de Runge-Kutta de cuarto orden y $h=0.1$. Compare con la solución exacta $y=\frac16t^3e^t-te^t+2e^t-t-2$. Muestre el primer paso.
""", BU + "ejercicio 3a del conjunto 5.9, p. 337.",
r"""
Con $u_1=y$ y $u_2=y'$: \ $u_1'=u_2$, \ $u_2'=2u_2-u_1+te^t-t$, \ $u_1(0)=u_2(0)=0$.

Primer paso:""" + paso_rk4_sistema(f8, 0, [0., 0.], .1, ["u_1", "u_2"], d=8)[0] +
tabla_err(t8, [("RK4", U8[:, 0])], y8(t8), d=8) + r"""
Los errores no pasan de $10^{-5}$: con $h=0.1$, RK4 reproduce la solución con unas cinco cifras decimales correctas. Observe que la solución crece muy despacio al principio ($y\approx t^4/12$ cerca de $t=0$), porque $y$, $y'$, $y''$ y $y'''$ valen cero en $t=0$.
""")

# 9. Burden 5.9 4a
f9 = lambda t, u: np.array([u[1], 3 * u[1] - 2 * u[0] + 6 * np.exp(-t)])
y9 = lambda t: 2 * np.exp(2 * t) - np.exp(t) + np.exp(-t)
t9, U9 = rk4(f9, 0, np.array([2., 2.]), 1, .1)
assert abs(referencia(f9, 0, np.array([2., 2.]), t9)[:, 0] - y9(t9)).max() < 1e-9
ej("Burden 5.9 4a",
r"""
Reduzca la ecuación
\[
y''-3y'+2y=6e^{-t},\qquad 0\le t\le1,\qquad y(0)=y'(0)=2,
\]
a un sistema de primer orden y aproxime su solución con el método de Runge-Kutta de cuarto orden y $h=0.1$. Compare con la solución exacta $y=2e^{2t}-e^t+e^{-t}$. Muestre el primer paso.
""", BU + "ejercicio 4a del conjunto 5.9, p. 338.",
r"""
Con $u_1=y$ y $u_2=y'$: \ $u_1'=u_2$, \ $u_2'=3u_2-2u_1+6e^{-t}$, \ $u_1(0)=u_2(0)=2$.

Primer paso:""" + paso_rk4_sistema(f9, 0, [2., 2.], .1, ["u_1", "u_2"])[0] +
tabla_err(t9, [("RK4", U9[:, 0])], y9(t9), d=7) + r"""
Los errores son del orden de $10^{-4}$ y crecen con $t$ junto con el término $2e^{2t}$; el error relativo se mantiene por debajo de $0.003\%$. También se puede comparar $u_2$ con $y'=4e^{2t}-e^t-e^{-t}$.
""")

# 10. Chapra 25.24
f10 = lambda t, u: np.array([u[1], -4 * u[0]])
t10, E10 = euler(f10, 0, np.array([1., 0.]), 4, .125); _, R10 = rk4(f10, 0, np.array([1., 0.]), 4, .125)
idx10 = [8, 16, 24, 32]; Ee10 = E10[:, 0] ** 2 + E10[:, 1] ** 2 / 4; Er10 = R10[:, 0] ** 2 + R10[:, 1] ** 2 / 4
ej("Chapra 25.24",
r"""
Dadas las condiciones iniciales $y(0)=1$ y $y'(0)=0$, resuelva el problema de valor inicial
\[
\frac{d^2y}{dt^2}+4y=0
\]
de $t=0$ a $4$ con a) el método de Euler y b) el método de Runge-Kutta de cuarto orden, ambos con $h=0.125$. Compare con la solución exacta $y=\cos2t$.

c) La cantidad $E=y^2+\frac14\left(y'\right)^2$ (proporcional a la energía del oscilador) es constante en la solución exacta. Calcule cómo cambia en cada método y demuestre que Euler la multiplica por $1+4h^2$ en cada paso.
""", CH + "problema 25.24, pp. 585--586 (inciso c agregado).",
r"""
Con $z=y'$: \ $y'=z$, \ $z'=-4y$, \ $y(0)=1$, $z(0)=0$. Primer paso de Euler: $y_1=1+0.125(0)=1$, $z_1=0+0.125(-4)=-0.5$.
""" + tabla([("t", t10[idx10]), (r"y\ \text{Euler}", E10[idx10, 0]), (r"y\ \text{RK4}", R10[idx10, 0]), (r"\cos2t", np.cos(2 * t10[idx10])),
             (r"E\ \text{Euler}", Ee10[idx10]), (r"E\ \text{RK4}", Er10[idx10])]) + r"""
c) Euler: $y_{i+1}=y_i+hz_i$, $z_{i+1}=z_i-4hy_i$. Entonces
\[
y_{i+1}^2+\tfrac14z_{i+1}^2=y_i^2+2hy_iz_i+h^2z_i^2+\tfrac14\left(z_i^2-8hy_iz_i+16h^2y_i^2\right)=\left(1+4h^2\right)\left(y_i^2+\tfrac14z_i^2\right).
\]
Con $h=0.125$, el factor es $1.0625$ y en 32 pasos $E$ crece a $1.0625^{32}=""" + num(1.0625 ** 32, 3) + r"""$: Euler «crea» energía y la amplitud de la oscilación crece (a $\sqrt{""" + num(1.0625 ** 32, 3) + r"""}\approx""" + num(1.0625 ** 16, 2) + r"""$). RK4 conserva $E$ casi exactamente (pierde un poco más de $10^{-4}$ en $t=4$: en RK4 la energía decae muy lentamente) y sigue a $\cos2t$ con errores menores que $3\times10^{-4}$. Para sistemas oscilatorios sin amortiguamiento, Euler no sirve aunque $h$ sea pequeño en apariencia.
""")
assert abs(Ee10[-1] - 1.0625 ** 32) < 1e-10 and 1e-4 < abs(Er10[-1] - 1) < 2e-4 and abs(R10[:, 0] - np.cos(2 * t10)).max() < 3e-4

# 11. Burden 5.9 2a
f11 = lambda t, u: np.array([u[0] - u[1] + 2, -u[0] + u[1] + 4 * t])
u11 = lambda t: np.column_stack([-np.exp(2 * t) / 2 + t ** 2 + 2 * t - .5, np.exp(2 * t) / 2 + t ** 2 - .5])
t11, U11 = rk4(f11, 0, np.array([-1., 0.]), 1, .1); comprobar(f11, 0, np.array([-1., 0.]), t11, u11(t11)); X11 = u11(t11)
ej("Burden 5.9 2a",
r"""
Use el método de Runge-Kutta de cuarto orden para sistemas para aproximar la solución de
\[
u_1'=u_1-u_2+2,\quad u_1(0)=-1;\qquad u_2'=-u_1+u_2+4t,\quad u_2(0)=0;\qquad 0\le t\le1,\quad h=0.1,
\]
y compare con la solución exacta $u_1=-\frac12e^{2t}+t^2+2t-\frac12$, $u_2=\frac12e^{2t}+t^2-\frac12$. Muestre el primer paso.
""", BU + "ejercicio 2a del conjunto 5.9, p. 337.",
r"Primer paso:" + paso_rk4_sistema(f11, 0, [-1., 0.], .1, ["u_1", "u_2"], d=8)[0] +
tabla([("t", t11[::2]), (r"u_1\ \text{RK4}", U11[::2, 0]), (r"u_1\ \text{exacta}", X11[::2, 0]), (r"u_2\ \text{RK4}", U11[::2, 1]), (r"u_2\ \text{exacta}", X11[::2, 1]),
       (r"\max|E|", [sig(v, 3) for v in abs(U11[::2] - X11[::2]).max(axis=1)])], d=7) + r"""
Los errores son del orden de $10^{-5}$. Observe que $u_1+u_2$ cumple $(u_1+u_2)'=2+4t$, cuya solución es $2t+2t^2-1$: RK4 la reproduce exactamente (salvo redondeo), porque integra sin error un polinomio de grado bajo.
""")
assert abs((U11[:, 0] + U11[:, 1]) - (2 * t11 + 2 * t11 ** 2 - 1)).max() < 1e-12

# ================================================================== AVANZADO
# 12. Chapra 25.1 (mismo trabajo)
met12 = [("Euler", euler, .125, 1), ("Heun", heun, .25, 2), ("Punto medio", pm, .25, 2), ("Ralston", ralston, .25, 2), ("RK4", rk4, .5, 4)]
res12 = [(n, h, int(round(2 / h)) * q, m(f3, 0, 1., 2, h)[1][-1]) for n, m, h, q in met12]
ej("Chapra 25.1 (adaptado): mismo trabajo",
r"""
Para el problema $\dfrac{dy}{dt}=yt^3-1.1y$, $y(0)=1$, cuya solución exacta es $y=e^{t^4/4-1.1t}$, se quiere calcular $y(2)$ gastando exactamente 16 evaluaciones de $f$.

a) ¿Qué tamaño de paso corresponde a 16 evaluaciones con Euler (1 evaluación por paso), con los métodos RK de segundo orden (2 por paso) y con RK4 (4 por paso)?

b) Calcule $y(2)$ con Euler, Heun, punto medio, Ralston y RK4 con esos pasos, y ordene los métodos por su error.

c) ¿Qué conclusión se obtiene sobre la eficiencia de los métodos de orden alto?
""", CH + "problema 25.1, p. 584 (adaptado: comparación con el mismo número de evaluaciones de $f$).",
r"""
a) De $t=0$ a $2$: Euler con 16 pasos, $h=0.125$; RK2 con 8 pasos, $h=0.25$; RK4 con 4 pasos, $h=0.5$.

b) Exacta: $y(2)=e^{4-2.2}=e^{1.8}=""" + num(y3(2), 6) + r"""$.
\[
\begin{array}{lcccc} \text{Método} & h & \text{Evaluaciones} & y(2) & |E|\\ \hline
""" + r"\\ ".join(rf"\text{{{n}}} & {num(h,3)} & {q} & {num(v,6)} & {num(abs(v-y3(2)),4)}" for n, h, q, v in sorted(res12, key=lambda r: abs(r[3] - y3(2)))) + r"""
\end{array}
\]
c) Con el mismo costo, RK4 tiene el menor error y Euler el mayor (unas """ + num(abs(res12[0][3] - y3(2)) / abs(res12[-1][3] - y3(2)), 0) + r""" veces el de RK4). En este problema la solución crece muy rápido al final y todos los métodos tienen errores grandes en $t=2$, pero el orden alto compensa el mayor número de evaluaciones por paso. Entre los RK2, el más exacto aquí es """ + sorted(res12[1:4], key=lambda r: abs(r[3] - y3(2)))[0][0] + r"""; cuál RK2 es mejor depende del problema.
""")

# 13. Burden 5.2 11 (adaptado a RK4)
R13 = lambda h: 1 - h + h ** 2 / 2 - h ** 3 / 6 + h ** 4 / 24
hs13 = [1., .5, .25, .2, .1]; w13 = [5 + R13(h) ** round(5 / h) for h in hs13]; ex13 = 5 + np.exp(-5)
for h, w in zip(hs13, w13):
    assert abs(rk4(lambda t, y: -y + t + 1, 0, 1., 5, h)[1][-1] - w) < 1e-12
E13 = [abs(ex13 - w) for w in w13]
ej("Burden 5.2 11 (adaptado a RK4)",
r"""
Considere otra vez el problema $y'=-y+t+1$, \ $0\le t\le5$, \ $y(0)=1$, con solución exacta $y=e^{-t}+t$.

a) Demuestre que el método RK4 con paso $h$ da $w_i=t_i+R(h)^i$, donde
\[
R(h)=1-h+\frac{h^2}{2}-\frac{h^3}{6}+\frac{h^4}{24}.
\]
(Sugerencia: escriba $w_i=t_i+c_i$ y calcule las cuatro pendientes en función de $c_i$.)

b) Use a) para calcular $y(5)$ con $h=1$, $0.5$, $0.25$, $0.2$ y $0.1$, el error en cada caso y el orden observado. Compare $R(h)$ con $e^{-h}$.

c) ¿Para qué valores de $h$ es estable RK4 en el problema $y'=-y$? Compárelo con el límite de Euler.
""", BU + "ejercicio 11 del conjunto 5.2, p. 275 (adaptado: método RK4 en lugar de Euler).",
r"""
a) Con $w_i=t_i+c_i$, $f(t,w)=-w+t+1=1-c$ si $w=t+c$. Entonces $k_1=1-c_i$; $w_i+\frac h2k_1=\left(t_i+\frac h2\right)+c_i-\frac h2c_i$, así que $k_2=1-c_i\left(1-\frac h2\right)$; del mismo modo $k_3=1-c_i\left(1-\frac h2+\frac{h^2}{4}\right)$ y $k_4=1-c_i\left(1-h+\frac{h^2}{2}-\frac{h^3}{4}\right)$. Al sustituir,
\[
w_{i+1}=t_i+c_i+\frac h6\left(k_1+2k_2+2k_3+k_4\right)=t_i+h+c_i\left(1-h+\frac{h^2}{2}-\frac{h^3}{6}+\frac{h^4}{24}\right),
\]
es decir, $c_{i+1}=R(h)\,c_i$ y, como $c_0=1$, $w_i=t_i+R(h)^i$. $R(h)$ son los cinco primeros términos de la serie de $e^{-h}$.

b) Exacta: $y(5)=""" + num(ex13, 9) + r"""$.
\[
\begin{array}{cccccc} h & R(h) & e^{-h} & w=5+R^{5/h} & |E| & p\\ \hline
""" + r"\\ ".join(f"{num(h,2)} & {num(R13(h),8)} & {num(np.exp(-h),8)} & {num(w,9)} & {sig(E,3)} & " + (num(np.log(E13[k-1] / E) / np.log(hs13[k-1] / h), 2) if k else "") for k, (h, w, E) in enumerate(zip(hs13, w13, E13))) + r"""
\end{array}
\]
con $p=\ln\bigl(E(h_{\text{ant}})/E(h)\bigr)/\ln(h_{\text{ant}}/h)$. El orden observado se acerca a 4 cuando $h$ disminuye: al dividir $h$ entre 2 el error se divide aproximadamente entre 16.

c) Para $y'=-y$, RK4 multiplica la solución por $R(h)$ en cada paso: es estable si $|R(h)|<1$. Para $h>0$, $R(h)$ tiene un mínimo positivo y vuelve a valer 1 en $h\approx2.785$ (raíz de $-1+\frac h2-\frac{h^2}{6}+\frac{h^3}{24}=0$), así que RK4 es estable para $0<h<2.785$, frente a $0<h<2$ de Euler. Los métodos de mayor orden permiten pasos algo mayores, pero también tienen un límite.
""")
assert abs(brentq(lambda h: R13(h) - 1, 2, 3) - 2.785) < 1e-3

# 14. Burden 5.9 3c
f14 = lambda t, u: np.array([u[1], u[2], -2 * u[2] + u[1] + 2 * u[0] + np.exp(t)])
y14 = lambda t: 43 / 36 * np.exp(t) + np.exp(-t) / 4 - 4 / 9 * np.exp(-2 * t) + t * np.exp(t) / 6
t14, U14 = rk4(f14, 0, np.array([1., 2., 0.]), 3, .2)
assert abs(referencia(f14, 0, np.array([1., 2., 0.]), t14)[:, 0] - y14(t14)).max() < 1e-8
i14 = [0, 5, 10, 15]
ej("Burden 5.9 3c",
r"""
Considere la ecuación de tercer orden
\[
y'''+2y''-y'-2y=e^t,\qquad 0\le t\le3,\qquad y(0)=1,\quad y'(0)=2,\quad y''(0)=0 .
\]
a) Escríbala como un sistema de tres ecuaciones de primer orden.

b) Verifique que $y=\frac{43}{36}e^t+\frac14e^{-t}-\frac49e^{-2t}+\frac16te^t$ es la solución exacta (compruebe al menos las condiciones iniciales).

c) Calcule a mano el primer paso de RK4 con $h=0.2$ y luego, con Python, la solución hasta $t=3$. Compare con la solución exacta.
""", BU + "ejercicio 3c del conjunto 5.9, p. 337.",
r"""
a) Con $u_1=y$, $u_2=y'$, $u_3=y''$:
\[
u_1'=u_2,\qquad u_2'=u_3,\qquad u_3'=-2u_3+u_2+2u_1+e^t,\qquad (u_1,u_2,u_3)(0)=(1,2,0).
\]
b) $y(0)=\frac{43}{36}+\frac14-\frac49=\frac{43+9-16}{36}=1$. $y'=\frac{43}{36}e^t-\frac14e^{-t}+\frac89e^{-2t}+\frac16(1+t)e^t$, y $y'(0)=\frac{43}{36}-\frac{9}{36}+\frac{32}{36}+\frac{6}{36}=2$. $y''=\frac{43}{36}e^t+\frac14e^{-t}-\frac{16}9e^{-2t}+\frac16(2+t)e^t$, y $y''(0)=\frac{43+9-64+12}{36}=0$. Al sustituir, los términos $e^{-t}$ y $e^{-2t}$ (soluciones de la homogénea, con raíces $r=-1,-2$) y $\frac{43}{36}e^t$ ($r=1$) se anulan, y $\frac16te^t$ produce el término $e^t$ (resonancia con la raíz $r=1$).

c) Primer paso:""" + paso_rk4_sistema(f14, 0, [1., 2., 0.], .2, ["u_1", "u_2", "u_3"])[0] +
tabla_err(t14[i14 + [15]][:4], [("RK4", U14[i14, 0])], y14(t14[i14])) + r"""
En $t=3$: RK4 da $""" + num(U14[-1, 0], 6) + r"$ y la exacta es $" + num(y14(3), 6) + r"""$ (error relativo """ + num(abs(U14[-1, 0] - y14(3)) / y14(3) * 100, 4) + r"""~\%). El error absoluto crece con $t$ porque la solución crece como $te^t$, pero el error relativo se mantiene pequeño.
""")

# 15. Burden 5.9 10
f15 = lambda t, x: np.array([x[0] * (4 - 3e-4 * x[0] - 4e-4 * x[1]), x[1] * (2 - 2e-4 * x[0] - 1e-4 * x[1])])
t15, X15 = rk4(f15, 0, np.array([1e4, 1e4]), 4, .1); ref15 = referencia(f15, 0, np.array([1e4, 1e4]), t15)
assert (abs(X15 - ref15) / np.maximum(abs(ref15), 1)).max() < 1e-3, (abs(X15 - ref15) / np.maximum(abs(ref15), 1)).max()
ej("Burden 5.9 10",
r"""
Dos especies compiten por el mismo alimento. Si $x_1(t)$ y $x_2(t)$ son sus poblaciones, se supone que
\[
\frac{dx_1}{dt}=x_1\left(4-0.0003x_1-0.0004x_2\right),\qquad \frac{dx_2}{dt}=x_2\left(2-0.0002x_1-0.0001x_2\right).
\]
a) Encuentre todos los puntos de equilibrio (soluciones constantes) con $x_1,x_2\ge0$.

b) Si cada especie tiene inicialmente 10\,000 individuos, resuelva el sistema con RK4 y $h=0.1$ para $0\le t\le4$. Presente los valores cada 0.5 unidades de tiempo.

c) ¿Hay una solución estable a la que tiendan las poblaciones? ¿Coexisten las dos especies?
""", BU + "ejercicio 10 del conjunto 5.9, pp. 338--339.",
r"""
a) $x_1'=0$ si $x_1=0$ o $0.0003x_1+0.0004x_2=4$; $x_2'=0$ si $x_2=0$ o $0.0002x_1+0.0001x_2=2$. Los equilibrios son
\[
(0,0),\qquad (0,\ 20\,000),\qquad (13\,333.3,\ 0),\qquad (8000,\ 4000),
\]
donde el último resulta de resolver $0.0003x_1+0.0004x_2=4$ y $0.0002x_1+0.0001x_2=2$ simultáneamente.

b) Primer paso: $\mathbf f(0,10^4,10^4)=(""" + num(f15(0, [1e4, 1e4])[0]) + ", " + num(f15(0, [1e4, 1e4])[1]) + r""")$; las dos poblaciones empiezan disminuyendo, porque la suma de la competencia supera las tasas de natalidad.
""" + tabla([("t", t15[::5]), ("x_1", X15[::5, 0]), ("x_2", X15[::5, 1])], d=1) + r"""
(con \texttt{solve\_ivp} y tolerancias de $10^{-12}$ los valores difieren en menos de 0.1~\%).

c) La especie 1 se extingue y la especie 2 tiende a $20\,000$: el equilibrio $(0,\,20\,000)$ es estable. El equilibrio de coexistencia $(8000,\,4000)$ existe, pero es inestable: cualquier pequeña perturbación aleja las poblaciones de él (es un punto de silla). El equilibrio $(13\,333,\,0)$ también es estable, así que el resultado depende de las condiciones iniciales: con otras poblaciones iniciales podría ganar la especie 1. En este modelo las dos especies no pueden coexistir de forma estable.
""")

# 16. Burden 5.9 9
f16 = lambda t, x: np.array([3 * x[0] - .002 * x[0] * x[1], .0006 * x[0] * x[1] - .5 * x[1]])
t16, X16 = rk4(f16, 0, np.array([1000., 500.]), 4, .1); ref16 = referencia(f16, 0, np.array([1000., 500.]), t16)
k16 = np.argmax(X16[:, 0]); assert abs(X16 - ref16).max() < 1.
ej("Burden 5.9 9",
r"""
En un modelo depredador-presa (Lotka-Volterra), $x_1(t)$ es la población de presas y $x_2(t)$ la de depredadores:
\[
\frac{dx_1}{dt}=k_1x_1-k_2x_1x_2,\qquad \frac{dx_2}{dt}=k_3x_1x_2-k_4x_2 ,
\]
con $k_1=3$, $k_2=0.002$, $k_3=0.0006$ y $k_4=0.5$. Las poblaciones iniciales son 1000 presas y 500 depredadores.

a) Resuelva el sistema para $0\le t\le4$ con RK4 y $h=0.1$. Presente los valores cada 0.5 unidades de tiempo y describa el fenómeno.

b) ¿Existe una solución estable (constante)? Si existe, ¿para qué valores de $x_1$ y $x_2$?
""", BU + "ejercicio 9 del conjunto 5.9, p. 338.",
r"""
a) Primer paso: $\mathbf f(0,1000,500)=(3000-1000,\ 300-250)=(2000,\ 50)$, así que al principio crecen las dos poblaciones.
""" + tabla([("t", t16[::5]), (r"x_1\ \text{(presas)}", X16[::5, 0]), (r"x_2\ \text{(depredadores)}", X16[::5, 1])], d=1) + r"""
(los valores coinciden con \texttt{solve\_ivp} con un error menor que una unidad). Las presas crecen rápido (el mayor valor en los nodos es de unas """ + num(X16[k16, 0], 0) + r""" en $t\approx""" + num(t16[k16], 1) + r"""$); con tantas presas los depredadores aumentan, y entonces las presas caen casi a cero; después, sin alimento, los depredadores disminuyen. El proceso es cíclico: los picos de los depredadores van retrasados respecto a los de las presas.

b) Las soluciones constantes cumplen $x_1(k_1-k_2x_2)=0$ y $x_2(k_3x_1-k_4)=0$. Además de $(0,0)$, la solución de equilibrio es
\[
x_1=\frac{k_4}{k_3}=\frac{0.5}{0.0006}=833.3,\qquad x_2=\frac{k_1}{k_2}=\frac{3}{0.002}=1500 .
\]
Si las poblaciones empiezan exactamente ahí, permanecen constantes. Con otras condiciones iniciales las poblaciones oscilan alrededor de ese punto sin acercarse a él (ciclos cerrados): el equilibrio es estable en el sentido de que las trayectorias no se alejan indefinidamente, pero no es asintóticamente estable.
""")

# ================================================================== CÓDIGO
os.makedirs(CARPETA, exist_ok=True)
def programa(nombre, texto):
    with open(f"{CARPETA}/{nombre}", "w") as f:
        f.write(texto.lstrip())
    return ejecutar(CARPETA, nombre)

RK4PY = r'''
def rk4(f, x0, y0, xf, h):
    """Runge-Kutta clásico de cuarto orden (Chapra, ec. 25.40).
    y0 puede ser un número (una EDO) o una lista/arreglo (sistema).
    Devuelve los nodos x y una matriz y con una fila por nodo."""
    if h <= 0 or xf <= x0:
        raise ValueError("se requiere h > 0 y xf > x0")
    n = round((xf - x0) / h)
    if abs(x0 + n * h - xf) > 1e-9:
        raise ValueError("(xf - x0) debe ser múltiplo de h")
    x = x0 + h * np.arange(n + 1)
    y = np.zeros((n + 1, np.size(y0)))
    y[0] = y0
    for i in range(n):
        k1 = np.asarray(f(x[i], y[i]))                       # inicio
        k2 = np.asarray(f(x[i] + h / 2, y[i] + k1 * h / 2))  # punto medio, con k1
        k3 = np.asarray(f(x[i] + h / 2, y[i] + k2 * h / 2))  # punto medio, con k2
        k4 = np.asarray(f(x[i] + h, y[i] + k3 * h))          # final, con k3
        y[i + 1] = y[i] + (k1 + 2 * k2 + 2 * k3 + k4) / 6 * h
    return x, y
'''

# 17. Chapra 25.14
out = programa("U6-rk4.py", r'''
# Método clásico de Runge-Kutta de cuarto orden (Chapra, problema 25.14)
import numpy as np
''' + RK4PY + r'''

# Ejemplo 25.7a: polinomio de cuarto grado; RK4 debe ser exacto
f = lambda x, y: -2 * x**3 + 12 * x**2 - 20 * x + 8.5
exacta = lambda x: -0.5 * x**4 + 4 * x**3 - 10 * x**2 + 8.5 * x + 1
x, y = rk4(f, 0, 1, 4, 0.5)
print("Ejemplo 25.7a (h = 0.5)")
for xi, yi in zip(x, y[:, 0]):
    print(f"{xi:4.1f}  RK4 = {yi:9.5f}   exacta = {exacta(xi):9.5f}")

# Ejemplo 25.7b: un paso, mostrando las pendientes
g = lambda x, y: 4 * np.exp(0.8 * x) - 0.5 * y
h, y0 = 0.5, 2.0
k1 = g(0, y0)
k2 = g(h / 2, y0 + k1 * h / 2)
k3 = g(h / 2, y0 + k2 * h / 2)
k4 = g(h, y0 + k3 * h)
print("\nEjemplo 25.7b: k1 =", round(k1, 6), " k2 =", round(k2, 6),
      " k3 =", round(k3, 6), " k4 =", round(k4, 6))
x, y = rk4(g, 0, 2, 0.5, 0.5)
yv = 4 / 1.3 * (np.exp(0.4) - np.exp(-0.25)) + 2 * np.exp(-0.25)
print(f"y(0.5) RK4 = {y[-1, 0]:.6f}   verdadero = {yv:.6f}")
''')
assert "3.751699" in out and "3.751521" in out and "3.510611" in out and "4.105603" in out
ej("Chapra 25.14",
r"""
Escriba en Python una función \texttt{rk4(f, x0, y0, xf, h)} para el método clásico de Runge-Kutta de cuarto orden, con validación de los datos de entrada, que sirva tanto para una EDO como para un sistema (\texttt{y0} escalar o vector). Pruébela con:

a) $y'=-2x^3+12x^2-20x+8.5$, $y(0)=1$, de $x=0$ a $4$ con $h=0.5$. Explique por qué el resultado coincide con la solución exacta $y=-0.5x^4+4x^3-10x^2+8.5x+1$.

b) $y'=4e^{0.8x}-0.5y$, $y(0)=2$, de $x=0$ a $0.5$ con $h=0.5$. Muestre las cuatro pendientes y compare con el valor verdadero $3.751521$.
""", CH + "problema 25.14, p. 584 (ejemplo 25.7, pp. 571--572).",
codigo("U6-rk4.py") + salida("U6-rk4.py") + r"""
a) Como $f$ solo depende de $x$, RK4 equivale a la regla de Simpson 1/3 en cada intervalo, que integra exactamente polinomios de hasta tercer grado; $f$ es cúbica, así que los resultados son exactos (el error de truncamiento local depende de $y^{(5)}$, que es cero para una cuártica).

b) Las pendientes coinciden con las del ejemplo 25.7 del libro ($k_1=3$, $k_2=3.510611$, $k_3=3.446785$, $k_4=4.105603$, pendiente promedio $\phi=3.503399$) y el error es de $1.8\times10^{-4}$ con un solo paso de $h=0.5$. El libro tiene dos erratas en este ejemplo: escribe $2+3.071785(0.5)$ en lugar de $2+3.446785(0.5)=3.723392$, y da $y(0.5)=3.751669$, cuando $2+3.503399(0.5)=3.751700$.
""")

# 18. Chapra 25.15
out = programa("U6-rk4-sistemas.py", r'''
# RK4 para sistemas de EDO (Chapra, problema 25.15; ejemplo 25.10)
import numpy as np
''' + RK4PY + r'''

def f(x, y):
    """Sistema del ejemplo 25.9: dy1/dx = -0.5 y1,  dy2/dx = 4 - 0.3 y2 - 0.1 y1."""
    y1, y2 = y
    return [-0.5 * y1, 4 - 0.3 * y2 - 0.1 * y1]


x, y = rk4(f, 0, [4, 6], 2, 0.5)
print("   x        y1          y2")
for xi, (a, b) in zip(x, y):
    print(f"{xi:4.1f}  {a:10.6f}  {b:10.6f}")

# Comprobación: y1 tiene solución exacta 4 e^(-0.5 x)
print("y1 exacta en x = 2:", round(4 * np.exp(-1.0), 6))
''')
for v in ["3.115234", "6.857670", "2.426171", "7.632106", "1.889523", "8.326886", "1.471577", "8.946865"]:
    assert v in out, v
ej("Chapra 25.15",
r"""
Escriba en Python un programa que resuelva sistemas de EDO de primer orden con el método de Runge-Kutta de cuarto orden. La función del sistema debe recibir $x$ y el vector $\mathbf y$ y devolver el vector de derivadas. Úselo para resolver
\[
\frac{dy_1}{dx}=-0.5y_1,\qquad \frac{dy_2}{dx}=4-0.3y_2-0.1y_1,\qquad y_1(0)=4,\quad y_2(0)=6,
\]
de $x=0$ a $2$ con $h=0.5$, y compare la primera variable con su solución exacta.
""", CH + "problema 25.15, p. 584 (ejemplo 25.10, pp. 575--576).",
codigo("U6-rk4-sistemas.py") + salida("U6-rk4-sistemas.py") + r"""
Los valores coinciden con la tabla del ejemplo 25.10 del libro. La clave al programar sistemas es calcular \emph{todas} las componentes de $\mathbf k_1$ antes de avanzar al punto medio, luego todas las de $\mathbf k_2$, y así sucesivamente: con arreglos de NumPy eso ocurre automáticamente. La solución exacta $y_1=4e^{-0.5x}$ da $y_1(2)=1.471518$, y RK4 se equivoca en $6\times10^{-5}$ con pasos de $0.5$.
""")

# 19. Chapra 25.5
out = programa("U6-rk2-seno.py", r'''
# Métodos de Runge-Kutta de segundo orden (Chapra, problema 25.5)
#   dy/dt = y sen^3(t),  y(0) = 1,  0 <= t <= 3,  h = 0.1
import numpy as np


def rk2(f, t0, y0, tf, h, a2):
    """RK de segundo orden: a2 = 1/2 Heun, a2 = 1 punto medio, a2 = 2/3 Ralston."""
    a1, p = 1 - a2, 1 / (2 * a2)
    n = round((tf - t0) / h)
    t = t0 + h * np.arange(n + 1)
    y = np.zeros(n + 1)
    y[0] = y0
    for i in range(n):
        k1 = f(t[i], y[i])
        k2 = f(t[i] + p * h, y[i] + p * k1 * h)
        y[i + 1] = y[i] + (a1 * k1 + a2 * k2) * h
    return t, y


f = lambda t, y: y * np.sin(t)**3
exacta = lambda t: np.exp(-np.cos(t) + np.cos(t)**3 / 3 + 2 / 3)
metodos = {"Heun": 1 / 2, "Punto medio": 1, "Ralston": 2 / 3}
res = {m: rk2(f, 0, 1, 3, 0.1, a2) for m, a2 in metodos.items()}
t = res["Heun"][0]
print("  t     Heun      P. medio   Ralston    exacta")
for i in range(0, len(t), 5):
    print(f"{t[i]:4.1f}" + "".join(f"  {res[m][1][i]:9.6f}" for m in metodos)
          + f"  {exacta(t[i]):9.6f}")
for m in metodos:
    print(f"{m:12s} máximo |error| = {np.max(abs(res[m][1] - exacta(t))):.2e}")
''')
ej("Chapra 25.5",
r"""
Resuelva el problema
\[
\frac{dy}{dt}=y\sin^3t,\qquad y(0)=1,
\]
de $t=0$ a $3$ con $h=0.1$, con tres métodos de Runge-Kutta de segundo orden: a) Heun sin corrector, b) punto medio y c) Ralston. Escriba en Python una sola función \texttt{rk2(f, t0, y0, tf, h, a2)} que implemente la familia RK2 en función del parámetro $a_2$ ($a_1=1-a_2$, $p_1=q_{11}=1/(2a_2)$). Obtenga la solución analítica y compare el error máximo de cada método.
""", CH + "problema 25.5, p. 584 (familia RK2: ecuaciones 25.33 a 25.35, sección 25.3.1).",
r"""
Solución analítica: $\dfrac{dy}{y}=\sin^3t\,dt$ y $\int\sin^3t\,dt=\int(1-\cos^2t)\sin t\,dt=-\cos t+\dfrac{\cos^3t}{3}$, así que
\[
y=\exp\left(-\cos t+\frac{\cos^3t}{3}+\frac23\right).
\]
""" + codigo("U6-rk2-seno.py") + salida("U6-rk2-seno.py") + r"""
Los tres métodos son de segundo orden y con $h=0.1$ tienen errores máximos de 0.005 a 0.008, que se acumulan sobre todo donde la solución crece más rápido ($t$ entre 1.5 y 2.5); en este problema el punto medio es el más exacto. La solución crece mientras $\sin t>0$ y se estabiliza cerca de $t=\pi$. Ninguno de los tres es mejor en todos los problemas: Ralston se diseñó para minimizar una cota del error de truncamiento, no el error de un problema particular.
""")

# 20. Chapra 25.3
out = programa("U6-sistema-euler-heun.py", r'''
# EDO de segundo orden con Euler y Heun (Chapra, problema 25.3)
#   y'' - 0.5 t + y = 0,  y(0) = 2,  y'(0) = 0   ->   y' = z,  z' = 0.5 t - y
import numpy as np


def f(t, u):
    y, z = u
    return np.array([z, 0.5 * t - y])


def euler(f, t0, u0, tf, h):
    n = round((tf - t0) / h)
    t = t0 + h * np.arange(n + 1)
    u = np.zeros((n + 1, len(u0)))
    u[0] = u0
    for i in range(n):
        u[i + 1] = u[i] + h * f(t[i], u[i])
    return t, u


def heun(f, t0, u0, tf, h):
    n = round((tf - t0) / h)
    t = t0 + h * np.arange(n + 1)
    u = np.zeros((n + 1, len(u0)))
    u[0] = u0
    for i in range(n):
        k1 = f(t[i], u[i])
        k2 = f(t[i + 1], u[i] + h * k1)       # predictor de Euler para todo el vector
        u[i + 1] = u[i] + h * (k1 + k2) / 2
    return t, u


exacta = lambda t: 0.5 * t + 2 * np.cos(t) - 0.5 * np.sin(t)
t, ue = euler(f, 0, [2, 0], 4, 0.1)
_, uh = heun(f, 0, [2, 0], 4, 0.1)
print("  t     y Euler    y Heun     exacta")
for i in range(0, len(t), 5):
    print(f"{t[i]:4.1f}  {ue[i, 0]:9.5f}  {uh[i, 0]:9.5f}  {exacta(t[i]):9.5f}")
print(f"Máximo |error|: Euler {np.max(abs(ue[:, 0] - exacta(t))):.4f},"
      f" Heun {np.max(abs(uh[:, 0] - exacta(t))):.5f}")
''')
ej("Chapra 25.3",
r"""
Utilice los métodos de a) Euler y b) Heun sin iteración para resolver
\[
\frac{d^2y}{dt^2}-0.5t+y=0,\qquad y(0)=2,\qquad y'(0)=0,
\]
de $t=0$ a $4$ con $h=0.1$. Escriba un programa en Python que convierta la ecuación en un sistema de primer orden y aplique los dos métodos. Compare las soluciones con la solución exacta $y=0.5t+2\cos t-0.5\sin t$ (verifíquela).
""", CH + "problema 25.3, p. 584 (en el libro la variable aparece como $x$ en el intervalo; se usa $t$).",
r"""
Con $z=y'$: $y'=z$, $z'=0.5t-y$. Verificación: $y''=-2\cos t+0.5\sin t$ y $y''-0.5t+y=-2\cos t+0.5\sin t-0.5t+0.5t+2\cos t-0.5\sin t=0$; además $y(0)=2$ y $y'(0)=0.5-0.5=0$.
""" + codigo("U6-sistema-euler-heun.py") + salida("U6-sistema-euler-heun.py") + r"""
Heun sigue la solución con errores de hasta una centésima. Euler acumula un error de décimas y su oscilación crece: para la parte oscilatoria ($y''+y=0$) cada paso de Euler multiplica la «energía» por $1+h^2$, así que la amplitud aumenta poco a poco aunque la solución verdadera tiene amplitud constante. En Heun el factor es $1+h^4/4$, prácticamente 1.
""")

# 21. Burden 5.4 28
out = programa("U6-tanque-conico.py", r'''
# Vaciado de un tanque cónico invertido con RK4 (Burden y Faires, 5.4, ejercicio 28)
#   dx/dt = -0.6 pi r^2 sqrt(2g) sqrt(x) / A(x)
import numpy as np

r, g, x0 = 0.1, 32.1, 8.0            # ft, ft/s^2, ft
# Volumen inicial 512 pi / 3 = (1/3) pi R^2 (8)  ->  R = 8 ft en x = 8: el radio a la altura x es x
A = lambda x: np.pi * x**2            # área de la sección transversal a la altura x
f = lambda t, x: -0.6 * np.pi * r**2 * np.sqrt(2 * g) * np.sqrt(x) / A(x)


def paso_rk4(f, t, x, h):
    k1 = f(t, x)
    k2 = f(t + h / 2, x + k1 * h / 2)
    k3 = f(t + h / 2, x + k2 * h / 2)
    k4 = f(t + h, x + k3 * h)
    return x + (k1 + 2 * k2 + 2 * k3 + k4) / 6 * h


h, t, x = 20.0, 0.0, x0
k = 0.6 * r**2 * np.sqrt(2 * g)       # dx/dt = -k x^(-3/2)
exacta = lambda t: (x0**2.5 - 2.5 * k * t) ** 0.4
while t < 600 - 1e-9:
    x = paso_rk4(f, t, x, h)
    t += h
print(f"a) Nivel a los 10 min: RK4 = {x:.5f} ft,  exacto = {exacta(600):.5f} ft")

# b) Se sigue integrando hasta que el siguiente paso deje x <= 0 (o no se pueda evaluar)
while True:
    with np.errstate(invalid="ignore"):
        x_nuevo = paso_rk4(f, t, x, h)
    if not np.isfinite(x_nuevo) or x_nuevo <= 0:
        break
    t, x = t + h, x_nuevo
print(f"b) Último nodo con agua: t = {t:.0f} s = {t / 60:.2f} min, x = {x:.4f} ft")
print(f"   Tiempo exacto de vaciado: {x0**2.5 / (2.5 * k):.0f} s = {x0**2.5 / (2.5 * k) / 60:.2f} min")
''')
T21 = 8 ** 2.5 / (2.5 * .6 * .01 * math.sqrt(64.2))
ej("Burden 5.4 28",
r"""
El agua sale de un tanque cónico invertido por un orificio circular en el vértice a una tasa
\[
\frac{dx}{dt}=-0.6\pi r^2\sqrt{2g}\,\frac{\sqrt x}{A(x)},
\]
donde $r$ es el radio del orificio, $x$ la altura del nivel del líquido medida desde el vértice del cono y $A(x)$ el área de la sección transversal del tanque a la altura $x$. Suponga $r=0.1$ ft, $g=32.1$ ft/s$^2$, y que el tanque tiene un nivel inicial de 8 ft y un volumen inicial de $512\pi/3$ ft$^3$. Escriba un programa en Python que use RK4 para hallar:

a) El nivel del agua después de 10 min, con $h=20$ s.

b) Cuándo quedará vacío el tanque, con una precisión de 1 min.
""", BU + "ejercicio 28 del conjunto 5.4, p. 292.",
r"""
Geometría: $V=\frac13\pi R^2(8)=\frac{512\pi}{3}$ da $R=8$ ft en $x=8$; por semejanza, el radio a la altura $x$ es $x$ y $A(x)=\pi x^2$. Entonces $\dfrac{dx}{dt}=-kx^{-3/2}$, con $k=0.6r^2\sqrt{2g}=""" + num(.6 * .01 * math.sqrt(64.2), 6) + r"""$, cuya solución exacta es $x^{5/2}=8^{5/2}-\frac52kt$.
""" + codigo("U6-tanque-conico.py") + salida("U6-tanque-conico.py") + r"""
El tanque se vacía en unos """ + num(T21 / 60, 1) + r""" min. Cerca de $x=0$ la pendiente $-kx^{-3/2}$ crece sin límite, así que RK4 no puede dar el último paso (aparecen raíces de números negativos); por eso el programa se detiene en el último nodo con agua, que queda a menos de un paso (20 s) del vaciado: suficiente para la precisión de 1 min que se pide.
""")

# ================================================================== APLICACIÓN
def cruce(t, y, nivel=0.):
    for i in range(len(t) - 1):
        if (y[i] - nivel) * (y[i + 1] - nivel) <= 0 and y[i] != y[i + 1]:
            return t[i] + (nivel - y[i]) * (t[i + 1] - t[i]) / (y[i + 1] - y[i])
    return None

# 22. Chapra 25.16
m22, k22 = 20., 20.
def x22(c, t):
    z = c / (2 * math.sqrt(k22 * m22)); wn = math.sqrt(k22 / m22)
    if z < 1:
        wd = wn * math.sqrt(1 - z * z); return np.exp(-z * wn * t) * (np.cos(wd * t) + z * wn / wd * np.sin(wd * t))
    if z == 1:
        return (1 + wn * t) * np.exp(-wn * t)
    r1 = -z * wn + wn * math.sqrt(z * z - 1); r2 = -z * wn - wn * math.sqrt(z * z - 1)
    return (r2 * np.exp(r1 * t) - r1 * np.exp(r2 * t)) / (r2 - r1)
res22 = {}
for c in (5., 40., 200.):
    t22, U = rk4(lambda t, u, c=c: np.array([u[1], -(c * u[1] + k22 * u[0]) / m22]), 0, np.array([1., 0.]), 15, .1)
    res22[c] = U[:, 0]; assert abs(U[:, 0] - x22(c, t22)).max() < 1e-4
i22 = [0, 20, 40, 60, 100, 150]
ej("Chapra 25.16",
r"""
El movimiento de un sistema masa-resorte amortiguado está descrito por
\[
m\frac{d^2x}{dt^2}+c\frac{dx}{dt}+kx=0,
\]
donde $x$ es el desplazamiento desde la posición de equilibrio (m), $t$ el tiempo (s), $m=20$ kg la masa y $c$ el coeficiente de amortiguamiento (N$\cdot$s/m). La constante del resorte es $k=20$ N/m, la velocidad inicial es cero y el desplazamiento inicial es $x=1$ m. El coeficiente $c$ toma tres valores: 5 (subamortiguado), 40 (amortiguamiento crítico) y 200 (sobreamortiguado).

a) Escriba la ecuación como un sistema de primer orden y verifique la clasificación de los tres casos.

b) Resuelva con RK4 y $h=0.1$ s de $t=0$ a $15$ s para los tres valores de $c$. Presente $x$ en $t=0$, 2, 4, 6, 10 y 15 s y describa las tres respuestas.
""", CH + "problema 25.16, pp. 584--585.",
r"""
a) Con $v=dx/dt$: \ $x'=v$, \ $v'=-(cv+kx)/m$, \ $x(0)=1$, $v(0)=0$. El amortiguamiento crítico es $c_c=2\sqrt{km}=2\sqrt{400}=40$ N$\cdot$s/m: con $c=5$, $\zeta=c/c_c=0.125<1$ (subamortiguado); con $c=40$, $\zeta=1$ (crítico); con $c=200$, $\zeta=5>1$ (sobreamortiguado). La frecuencia natural es $\omega_n=\sqrt{k/m}=1$ rad/s.

b)
""" + tabla([("t\\ (\\text{s})", t22[i22]), ("c=5", res22[5.][i22]), ("c=40", res22[40.][i22]), ("c=200", res22[200.][i22])], d=4) + r"""
Con $c=5$ la masa oscila con periodo $2\pi/\omega_d\approx""" + num(2 * np.pi / math.sqrt(1 - .125 ** 2), 2) + r"""$ s y amplitud que decae como $e^{-0.125t}$; con $c=40$ vuelve al equilibrio sin oscilar y en el menor tiempo posible; con $c=200$ tampoco oscila, pero regresa muy lentamente (dominado por $e^{-0.101t}$), porque el amortiguador frena demasiado. Las tres soluciones numéricas coinciden con las analíticas con errores menores que $10^{-4}$ (el mayor, en el caso sobreamortiguado, porque tiene una componente rápida $e^{-9.9t}$ y $h=0.1$ no es pequeño frente a ella).
""")

# 23. Chapra 25.19
g23, m23, cd23 = 9.81, 90., .225
F23 = lambda t, u: np.array([u[1], g23 - cd23 / m23 * u[1] ** 2])
t23, E23 = euler(F23, 0, np.array([0., 0.]), 25, .5); _, R23 = rk4(F23, 0, np.array([0., 0.]), 25, .5)
vt23 = math.sqrt(g23 * m23 / cd23); a23 = math.sqrt(g23 * cd23 / m23)
xex23 = lambda t: m23 / cd23 * np.log(np.cosh(a23 * t)); vex23 = lambda t: vt23 * np.tanh(a23 * t)
T23 = brentq(lambda t: xex23(t) - 1000, 1, 60); TE23 = cruce(t23, E23[:, 0], 1000); TR23 = cruce(t23, R23[:, 0], 1000)
i23 = [0, 10, 20, 30, 40]
ej("Chapra 25.19",
r"""
Si el arrastre es proporcional al cuadrado de la velocidad, la velocidad de un paracaidista se modela con
\[
\frac{dv}{dt}=g-\frac{c_d}{m}v^2,
\]
con $g=9.81$ m/s$^2$, $c_d=0.225$ kg/m (coeficiente de arrastre de segundo orden) y $m=90$ kg. Parte del reposo desde una altura de 1 km.

a) Plantee el sistema para la velocidad $v$ y la distancia recorrida $x$, y resuélvalo con el método de Euler y con RK4, ambos con $h=0.5$ s.

b) Determine, con cada método (interpolando linealmente entre nodos), en qué momento choca con el suelo, y compare con la solución exacta $v=v_t\tanh\left(\sqrt{gc_d/m}\,t\right)$, $x=\dfrac m{c_d}\ln\cosh\left(\sqrt{gc_d/m}\,t\right)$, con $v_t=\sqrt{gm/c_d}$.
""", CH + "problema 25.19, p. 585 (se fijó $h=0.5$ s y la velocidad inicial cero).",
r"""
a) $\dfrac{dx}{dt}=v$, \ $\dfrac{dv}{dt}=9.81-0.0025v^2$, \ $x(0)=v(0)=0$. Primer paso de Euler: $x_1=0$, $v_1=4.905$. Primer paso de RK4:""" +
paso_rk4_sistema(F23, 0, [0., 0.], .5, ["x", "v"])[0] +
tabla([("t", t23[i23]), (r"v\ \text{Euler}", E23[i23, 1]), (r"v\ \text{RK4}", R23[i23, 1]), (r"v\ \text{exacta}", vex23(t23[i23])),
       (r"x\ \text{Euler}", E23[i23, 0]), (r"x\ \text{RK4}", R23[i23, 0]), (r"x\ \text{exacta}", xex23(t23[i23]))], d=3) + r"""
b) Velocidad terminal: $v_t=\sqrt{9.81(90)/0.225}=""" + num(vt23, 3) + r"""$ m/s. Tiempo de llegada al suelo ($x=1000$ m): Euler """ + num(TE23, 2) + r""" s; RK4 """ + num(TR23, 2) + r""" s; exacto """ + num(T23, 2) + r""" s.

Euler subestima la distancia recorrida al principio (usa la velocidad al inicio de cada intervalo, que es la menor mientras el paracaidista acelera), así que llega más tarde. RK4 coincide con la solución exacta en varias cifras con el mismo paso.
""")

# 24. Chapra 28.46 (a y d)
Fa = lambda t, u: np.array([u[1], -2 * u[1] - 5 * u[0]])
Fd = lambda t, u: np.array([u[1], -5 * abs(u[1]) * u[1] - 5 * u[0] ** 3])
t24, A24 = rk4(Fa, 0, np.array([1., .5]), 8, .05); _, D24 = rk4(Fd, 0, np.array([1., .5]), 8, .05)
rA = referencia(Fa, 0, np.array([1., .5]), t24); rD = referencia(Fd, 0, np.array([1., .5]), t24)
assert abs(A24 - rA).max() < 1e-5 and abs(D24 - rD).max() < 2e-4
i24 = [0, 20, 40, 80, 120, 160]
ej("Chapra 28.46 (a y d)",
r"""
La ecuación siguiente describe el movimiento de un sistema masa-resorte con amortiguamiento del aire y resorte cúbico:
\[
m\frac{d^2x}{dt^2}+a\left|\frac{dx}{dt}\right|\frac{dx}{dt}+bx^3=0,
\]
donde $x$ es el desplazamiento desde la posición de equilibrio, $m=1$ kg, $a=5$ N/(m/s)$^2$ y $b=5$ N/m$^3$. Las condiciones iniciales son $x(0)=1$ m y $dx/dt(0)=0.5$ m/s.

a) Resuelva con RK4 y $h=0.05$ s, para $0\le t\le8$ s, la ecuación lineal similar $\ \dfrac{d^2x}{dt^2}+2\dfrac{dx}{dt}+5x=0$.

b) Resuelva con el mismo método la ecuación completamente no lineal.

c) Compare el desplazamiento y la velocidad de los dos modelos y describa el retrato de fase (velocidad contra desplazamiento) de cada uno.
""", CH + "problema 28.46, casos a) y d), pp. 650--651 (se fijaron el método y el paso).",
r"""
Con $v=dx/dt$: a) $x'=v$, $v'=-2v-5x$; b) $x'=v$, $v'=-5|v|v-5x^3$. Primer paso de b):""" +
paso_rk4_sistema(Fd, 0, [1., .5], .05, ["x", "v"])[0] +
tabla([("t", t24[i24]), (r"x\ \text{lineal}", A24[i24, 0]), (r"v\ \text{lineal}", A24[i24, 1]), (r"x\ \text{no lineal}", D24[i24, 0]), (r"v\ \text{no lineal}", D24[i24, 1])], d=4) + r"""
(con \texttt{solve\_ivp} y tolerancias de $10^{-12}$ las diferencias son menores que $10^{-5}$ en el modelo lineal y que $2\times10^{-4}$ en el no lineal, cuyo término $|v|v$ no es suave en $v=0$).

c) El modelo lineal es subamortiguado ($\zeta=1/\sqrt5\approx0.45$): oscila con frecuencia amortiguada $\omega_d=2$ rad/s y la amplitud decae como $e^{-t}$; en $t=8$ s ya es menor que $10^{-3}$ m. En el retrato de fase es una espiral que se cierra rápidamente hacia el origen. En el modelo no lineal, la fuerza del resorte ($5x^3$) y el amortiguamiento cuadrático se debilitan mucho para desplazamientos y velocidades pequeños: la masa cruza el equilibrio una sola vez en los 8 s (en $t\approx3.55$ s), llega a $x\approx-0.159$ m en $t\approx7.75$ s y regresa muy despacio. Su retrato de fase es una espiral que gira muy lentamente y se aprieta poco a poco hacia el origen: el sistema no lineal tarda mucho más en detenerse.
""")

# 25. Chapra 28.47
F25 = lambda t, u: np.array([u[1], (2.5 * np.sin(.5 * t) - 5 * abs(u[1]) * u[1] - 6 * u[0]) / 2])
t25, U25 = rk4(F25, 0, np.array([1., 0.]), 15, .05); r25 = referencia(F25, 0, np.array([1., 0.]), t25)
assert abs(U25 - r25).max() < 1e-5
i25 = list(range(0, 301, 40)); xp25 = 2.5 * np.sin(.5 * t25[-60:]) / 6
ej("Chapra 28.47",
r"""
Un sistema masa-resorte forzado, con amortiguamiento del aire, tiene la ecuación de movimiento
\[
m\frac{d^2x}{dt^2}+a\left|\frac{dx}{dt}\right|\frac{dx}{dt}+kx=F_0\sin\omega t,
\]
con $m=2$ kg, $a=5$ N/(m/s)$^2$, $k=6$ N/m, $F_0=2.5$ N y $\omega=0.5$ rad/s. Las condiciones iniciales son $x(0)=1$ m y $dx/dt(0)=0$. Resuelva la ecuación con RK4 y $h=0.05$ s para $0<t<15$ s. Presente el desplazamiento, la velocidad y la fuerza cada 2 s, y explique la respuesta.
""", CH + "problema 28.47, p. 651 (se fijaron el método y el paso).",
r"""
Sistema: $x'=v$, \ $v'=\left[2.5\sin(0.5t)-5|v|v-6x\right]/2$, \ $x(0)=1$, $v(0)=0$.
""" + tabla([("t", t25[i25]), ("x", U25[i25, 0]), ("v", U25[i25, 1]), (r"F=2.5\sin0.5t", 2.5 * np.sin(.5 * t25[i25]))], d=4) + r"""
(los valores coinciden con \texttt{solve\_ivp} en al menos cinco decimales). Al principio domina la condición inicial: la masa regresa desde $x=1$ con una oscilación rápida (frecuencia natural $\sqrt{k/m}=\sqrt3\approx1.73$ rad/s) que el amortiguamiento cuadrático apaga en pocos segundos. Después la masa sigue lentamente a la fuerza: como $\omega=0.5$ rad/s es mucho menor que la frecuencia natural, la respuesta es cuasiestática, $x\approx F(t)/k=0.417\sin(0.5t)$, en fase con la fuerza y con velocidades pequeñas.
""")
assert abs(U25[-60:, 0] - xp25).max() < .05

# 26. Burden 5.4 29
k26 = 6.22e-19; f26 = lambda t, x: k26 * (2e3 - x / 2) ** 2 * (2e3 - x / 2) ** 2 * (3e3 - 3 * x / 4) ** 3
v26 = {h: rk4(f26, 0, 0., .2, h)[1][-1] for h in (.02, .01, .005)}; ref26 = referencia(f26, 0, 0., np.array([0, .2]))[-1]
ej("Burden 5.4 29",
r"""
La reacción química irreversible en la que dos moléculas de dicromato de potasio sólido (K$_2$Cr$_2$O$_7$), dos de agua y tres átomos de azufre sólido se combinan para producir tres moléculas de dióxido de azufre gaseoso, cuatro de hidróxido de potasio sólido (KOH) y dos de óxido crómico sólido se representa como
\[
2\,\mathrm{K_2Cr_2O_7}+2\,\mathrm{H_2O}+3\,\mathrm{S}\longrightarrow4\,\mathrm{KOH}+2\,\mathrm{Cr_2O_3}+3\,\mathrm{SO_2}.
\]
Si inicialmente hay $n_1$ moléculas de K$_2$Cr$_2$O$_7$, $n_2$ de H$_2$O y $n_3$ de S, la cantidad $x(t)$ de KOH cumple
\[
\frac{dx}{dt}=k\left(n_1-\frac x2\right)^2\left(n_2-\frac x2\right)^2\left(n_3-\frac{3x}{4}\right)^3,\qquad x(0)=0,
\]
con $k=6.22\times10^{-19}$, $n_1=n_2=2\times10^3$ y $n_3=3\times10^3$. Use RK4 para determinar cuántas unidades de KOH se habrán formado después de 0.2 s. Pruebe con $h=0.02$, $0.01$ y $0.005$ s y decida qué resultado es confiable.
""", BU + "ejercicio 29 del conjunto 5.4, p. 293 (se fijaron los pasos).",
r"""
Pendiente inicial: $f(0,0)=6.22\times10^{-19}(2000)^4(3000)^3=""" + num(f26(0, 0), 2) + r"""$ unidades/s. Resultados en $t=0.2$ s:
\[
\begin{array}{cc} h\ (\mathrm{s}) & x(0.2)\\ \hline
""" + r"\\ ".join(f"{num(h,3)} & {num(v,2)}" for h, v in v26.items()) + r"""
\end{array}
\]
Con $h=0.02$ el resultado es absurdo: la pendiente inicial es tan grande ($\approx269$ unidades/s, con una escala de tiempo de pocas centésimas de segundo) que un paso de 0.02 s sobrepasa la zona de reacción. Con $h=0.01$ el error es de unas 19 unidades (1~\%) y con $h=0.005$ baja a menos de una unidad: se forman unas $\boxed{""" + num(ref26, 0) + r"""}$ unidades de KOH (la referencia de \texttt{solve\_ivp} da """ + num(ref26, 2) + r"""). La reacción se frena porque el factor $(n_3-3x/4)^3$ y los demás disminuyen a medida que se consumen los reactivos.
""")
assert abs(v26[.005] - ref26) < 1 and abs(v26[.02] - ref26) > 100

# 27. Chapra 28.10
tau, k27, CA0 = 5., .12, 20.
F27 = lambda t, u: np.array([(CA0 - u[0]) / tau - k27 * u[0], -u[1] / tau + k27 * u[0], (u[0] - u[2]) / tau - k27 * u[2], (u[1] - u[3]) / tau + k27 * u[2]])
t27, U27 = rk4(F27, 0, np.zeros(4), 10, .5); r27 = referencia(F27, 0, np.zeros(4), t27); assert abs(U27 - r27).max() < 1e-4
ss27 = np.linalg.solve(np.array([[-1 / tau - k27, 0, 0, 0], [k27, -1 / tau, 0, 0], [1 / tau, 0, -1 / tau - k27, 0], [0, 1 / tau, k27, -1 / tau]]), -np.array([CA0 / tau, 0, 0, 0]))
ej("Chapra 28.10",
r"""
La reacción $A\to B$ tiene lugar en dos reactores en serie, bien mezclados pero no en estado estable. Los balances de masa son
\[
\begin{aligned}
\frac{dC_{A1}}{dt}&=\frac1\tau\left(C_{A0}-C_{A1}\right)-kC_{A1}, & \frac{dC_{B1}}{dt}&=-\frac1\tau C_{B1}+kC_{A1},\\
\frac{dC_{A2}}{dt}&=\frac1\tau\left(C_{A1}-C_{A2}\right)-kC_{A2}, & \frac{dC_{B2}}{dt}&=\frac1\tau\left(C_{B1}-C_{B2}\right)+kC_{A2},
\end{aligned}
\]
donde $C_{A0}=20$ es la concentración de $A$ a la entrada del primer reactor, $\tau=5$ min el tiempo de residencia de cada reactor y $k=0.12$ min$^{-1}$ la constante de reacción. Todas las concentraciones valen cero al inicio. Encuentre las concentraciones durante los primeros 10 minutos de operación con RK4 y $h=0.5$ min, y compárelas con los valores de estado estable.
""", CH + "problema 28.10, p. 644 (en el libro la cuarta ecuación aparece con $-kC_{A2}$; aquí se usa $+kC_{A2}$, porque $B$ se produce en el segundo reactor; se fijaron el método y el paso).",
r"""
Primer paso: $\mathbf f(0,\mathbf 0)=(4,0,0,0)$; solo $C_{A1}$ empieza a cambiar, y las demás concentraciones arrancan con retraso.
""" + tabla([("t\\ (\\text{min})", t27[::4]), ("C_{A1}", U27[::4, 0]), ("C_{B1}", U27[::4, 1]), ("C_{A2}", U27[::4, 2]), ("C_{B2}", U27[::4, 3])], d=4) + r"""
Estado estable (derivadas iguales a cero): $C_{A1}=\dfrac{C_{A0}}{1+k\tau}=""" + num(ss27[0], 4) + r"$, $C_{B1}=k\tau C_{A1}=" + num(ss27[1], 4) + r"$, $C_{A2}=\dfrac{C_{A1}}{1+k\tau}=" + num(ss27[2], 4) + r"$, $C_{B2}=" + num(ss27[3], 4) + r"""$ (note que $C_{A2}+C_{B2}=C_{A0}$ y $C_{A1}+C_{B1}=C_{A0}$: se conserva la masa). A los 10 min el primer reactor ya está cerca del estado estable, mientras que el segundo todavía no, porque recibe la salida del primero con retraso. Los resultados de RK4 coinciden con \texttt{solve\_ivp} en cuatro decimales.
""")

# 28. Chapra 25.25
d28 = .22; A28 = math.pi * d28 ** 2 / 4; cd28 = .5 * 1.3 * A28 * .52; m28 = .4
F28 = lambda t, u: np.array([u[1], -9.81 - cd28 / m28 * u[1] * abs(u[1])])
t28, U28 = rk4(F28, 0, np.array([0., 40.]), 6, .05)
tm28 = cruce(t28, U28[:, 1], 0.); ym28 = np.interp(tm28, t28, U28[:, 0]); tc28 = cruce(t28[1:], U28[1:, 0], 0.); vc28 = np.interp(tc28, t28, U28[:, 1])
ymax_ex = m28 / (2 * cd28) * math.log(1 + cd28 * 40 ** 2 / (m28 * 9.81))
assert abs(ym28 - ymax_ex) < .01
i28 = list(range(0, 101, 20))
ej("Chapra 25.25",
r"""
Use las ecuaciones siguientes para calcular la velocidad y la posición de un balón de fútbol pateado verticalmente hacia arriba con una velocidad inicial de 40 m/s:
\[
\frac{dy}{dt}=v,\qquad \frac{dv}{dt}=-g-\frac{c_d}{m}\,v\,|v|,
\]
donde $y$ es la altura (m), $v$ la velocidad hacia arriba (m/s), $g=9.81$ m/s$^2$, $m$ la masa (kg) y $c_d=\frac12\rho AC_d$ el coeficiente de arrastre (kg/m), con $\rho$ la densidad del aire, $A$ el área de la sección transversal y $C_d$ el coeficiente de arrastre adimensional. Use $d=22$ cm (diámetro), $m=0.4$ kg, $\rho=1.3$ kg/m$^3$ y $C_d=0.52$.

a) Calcule $c_d$ y resuelva con RK4 y $h=0.05$ s.

b) Determine (interpolando entre nodos) la altura máxima y el instante en que se alcanza, y el instante y la velocidad con que el balón vuelve al suelo. Compare con el caso sin arrastre.
""", CH + "problema 25.25, p. 586 (se fijaron el método y el paso).",
r"""
a) $A=\pi(0.22)^2/4=""" + num(A28, 5) + r"""$ m$^2$ y $c_d=\frac12(1.3)(""" + num(A28, 5) + r""")(0.52)=""" + num(cd28, 6) + r"""$ kg/m. El término $v|v|$ hace que el arrastre siempre se oponga al movimiento.
""" + tabla([("t\\ (\\text{s})", t28[i28]), ("y\\ (\\text{m})", U28[i28, 0]), ("v\\ (\\text{m/s})", U28[i28, 1])], d=3) + r"""
b) Altura máxima ($v=0$): $t\approx""" + num(tm28, 3) + r"""$ s, $y_{\max}\approx""" + num(ym28, 2) + r"""$ m. Regreso al suelo ($y=0$): $t\approx""" + num(tc28, 2) + r"""$ s, con $v\approx""" + num(vc28, 2) + r"""$ m/s.

Sin arrastre: $y_{\max}=40^2/(2g)=""" + num(1600 / 19.62, 2) + r"""$ m en $t=40/g=""" + num(40 / 9.81, 3) + r"""$ s, y el balón volvería a los $""" + num(80 / 9.81, 2) + r"""$ s con 40 m/s. El arrastre reduce la altura a cerca de la tercera parte y el balón regresa con menos de la mitad de la velocidad inicial (la velocidad terminal es $\sqrt{mg/c_d}=""" + num(math.sqrt(m28 * 9.81 / cd28), 2) + r"""$ m/s). La altura máxima coincide con la fórmula exacta de la subida, $y_{\max}=\frac{m}{2c_d}\ln\left(1+\frac{c_dv_0^2}{mg}\right)=""" + num(ymax_ex, 2) + r"""$ m.
""")

# 29. Chapra 28.3 y 28.35
F29 = lambda R: (lambda t, u: np.array([u[1], (np.sin(math.sqrt(3.5) * t) - R * u[1] - u[0] / .25) / 1.]))
q29 = lambda t: -1.8708 * np.sin(2 * t) + 2 * np.sin(1.8708 * t)
q29e = lambda t: -math.sqrt(3.5) * np.sin(2 * t) + 2 * np.sin(math.sqrt(3.5) * t)
t29, U29 = rk4(F29(0.), 0, np.array([0., 0.]), 100, .1); _, V29 = rk4(F29(.025), 0, np.array([0., 0.]), 100, .1)
_, W29 = rk4(F29(0.), 0, np.array([0., 0.]), 100, .05)
rV29 = referencia(F29(.025), 0, np.array([0., 0.]), t29)
i29 = [100, 500, 1000]
ej("Chapra 28.3 y 28.35",
r"""
Cuando se cierra el interruptor de un circuito RLC alimentado por una fuente $E(t)$, la carga $q$ del capacitor y la corriente $i$ cumplen
\[
L\frac{di}{dt}+Ri+\frac qC-E(t)=0,\qquad i=\frac{dq}{dt},
\]
con $q(0)=i(0)=0$. Suponga $L=1$ H, $C=0.25$ F y $E(t)=E_0\sin\omega t$, con $E_0=1$ V y $\omega^2=3.5$ s$^{-2}$.

a) Con $R=0$ la solución analítica es $q(t)=-1.8708\sin2t+2\sin(1.8708t)$. Resuelva el sistema con RK4 y $h=0.1$ s hasta $t=100$ s y compare $q$ con la solución analítica en $t=10$, 50 y 100 s. Repita con $h=0.05$ s.

b) Repita el cálculo con $R=0.025\ \Omega$ y describa el efecto de la resistencia.
""", CH + "sección 28.3, pp. 637--638, y problema 28.35, p. 649 (se fijaron el método y los pasos).",
r"""
Sistema: $q'=i$, \ $i'=\left[E_0\sin\omega t-Ri-q/C\right]/L$. Frecuencia natural $p=1/\sqrt{LC}=2$ rad/s y de la fuente $\omega=\sqrt{3.5}=""" + num(math.sqrt(3.5), 4) + r"""$ rad/s, muy cercanas: la respuesta presenta pulsaciones (batidos) con periodo $2\pi/(p-\omega)\approx""" + num(2 * np.pi / (2 - math.sqrt(3.5)), 1) + r"""$ s y amplitud de hasta casi 4 C.

a) (la analítica se evaluó con $\sqrt{3.5}$ completo; con $1.8708$ los valores cambian en la cuarta cifra)
\[
\begin{array}{cccc} t\ (\mathrm s) & q\ \text{RK4},\ h=0.1 & q\ \text{RK4},\ h=0.05 & q\ \text{analítica}\\ \hline
""" + r"\\ ".join(f"{num(t29[i],0)} & {num(U29[i,0],5)} & {num(W29[2*i,0],5)} & {num(q29e(t29[i]),5)}" for i in i29) + r"""
\end{array}
\]
Con $h=0.1$ el error crece con el tiempo (en $t=100$ s es de $""" + sig(abs(U29[-1, 0] - q29e(100)), 2) + r"""$), porque es un intervalo largo con muchas oscilaciones y RK4 acumula pequeños errores de fase; con $h=0.05$ el error se divide aproximadamente entre 16 ($""" + sig(abs(W29[-1, 0] - q29e(100)), 2) + r"""$), como corresponde a un método de cuarto orden.

b) Con $R=0.025\ \Omega$: $q(10)=""" + num(V29[100, 0], 4) + r"$, $q(50)=" + num(V29[500, 0], 4) + r"$, $q(100)=" + num(V29[1000, 0], 4) + r"""$ C (con \texttt{solve\_ivp}: """ + ", ".join(num(rV29[i, 0], 4) for i in i29) + r"""). La resistencia disipa energía: la respuesta libre a la frecuencia natural se amortigua (como $e^{-Rt/(2L)}=e^{-0.0125t}$) y las pulsaciones se atenúan, de modo que a largo plazo solo queda la oscilación forzada con la frecuencia de la fuente, de amplitud cercana a $E_0/\left[L(p^2-\omega^2)\right]=2$ C. En $t=100$ s la parte libre todavía conserva cerca del 30~\% de su amplitud inicial ($e^{-1.25}\approx0.29$), así que las pulsaciones aún se notan, pero mucho más débiles que con $R=0$.
""")
assert abs(U29[-1, 0] - q29e(100)) / abs(W29[-1, 0] - q29e(100)) > 10

# ------------------------------------------------------------------ SALIDA
if __name__ == "__main__":
    escribir(EJ, BANCO, "rk", "EDO: métodos de Runge-Kutta y sistemas de EDO",
             {"basico": [1, 2, 3, 4, 5], "intermedio": [6, 7, 8, 9, 10, 11],
              "avanzado": [12, 13, 14, 15, 16], "codigo": [17, 18, 19, 20, 21],
              "aplicacion": [22, 23, 24, 25, 26, 27, 28, 29]}, "gen_runge_kutta.py")
    print(len(EJ), "ejercicios")
