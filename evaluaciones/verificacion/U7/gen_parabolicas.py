"""Genera bancos/U7-parabolicas (ejercicios.tex y niveles.tex) y ejecuta los programas de codigo/.
Ejecutar: python3 verificacion/U7/gen_parabolicas.py
Todas las cifras se calculan aquí con NumPy (métodos explícito, implícito simple y Crank-Nicolson
escritos como sistemas de EDO). Se comprobaron contra los resultados publicados: ejemplos 30.1 a 30.4
(tabla 30.1) y sección 32.1 de Chapra, y las respuestas del conjunto 12.2 de Burden
(ejercicios 1, 3, 5, 7, 9 y 19)."""
import math
import os
import re
import numpy as np
from lib7 import *
import lib7

_num = num
def num(x, d=4):
    """Como num de lib, pero sin notación e: los números muy pequeños van en notación científica de LaTeX."""
    s = _num(x, d)
    return sig(x, 3) if "e" in s else s
lib7.num = num

BANCO = "U7-parabolicas"
CARPETA = f"{RAIZ}/bancos/{BANCO}/codigo"
EJ = []
def ej(com, enun, fuente, sol):
    EJ.append((com, enun.strip(), fuente, sol.strip()))
def codigo(f):
    return r"\VerbatimInput[fontsize=\small,frame=single]{\RaizBanco bancos/" + BANCO + "/codigo/" + f + "}"
def salida(f):
    return r"\VerbatimInput[fontsize=\small,frame=lines,label=Salida]{\RaizBanco bancos/" + BANCO + "/codigo/" + f.replace(".py", "-salida.txt") + "}"
def cerca(a, b, tol):
    assert abs(a - b) <= tol, (a, b)
Z = lambda t: 0.0

EXPL = r"""\[
T_i^{l+1}=T_i^l+\lambda\left(T_{i+1}^l-2T_i^l+T_{i-1}^l\right),\qquad \lambda=\frac{k\,\Delta t}{(\Delta x)^2}
\]"""
IMPL = r"""\[
-\lambda T_{i-1}^{l+1}+(1+2\lambda)\,T_i^{l+1}-\lambda T_{i+1}^{l+1}=T_i^l
\]"""
CN = r"""\[
-\lambda T_{i-1}^{l+1}+2(1+\lambda)\,T_i^{l+1}-\lambda T_{i+1}^{l+1}=\lambda T_{i-1}^l+2(1-\lambda)\,T_i^l+\lambda T_{i+1}^l
\]"""
BARRA = (r"una barra delgada y aislada de 10 cm de largo, de aluminio ($k=0.835$ cm$^2$/s), con $\Delta x=2$ cm "
         r"(nodos interiores en $x=2,4,6,8$ cm). En $t=0$ la barra está a 0~°C y los extremos se fijan en $T(0)=100$~°C y "
         r"$T(10)=50$~°C")

def vec_t(v, d=6):
    return "(" + r",\allowbreak\ ".join(num(x, d) for x in v) + ")"

def pasos_explicito(T0, lam, n, izq, der, d=6, nombre="T"):
    """Texto de n pasos del método explícito con extremos de Dirichlet (valores constantes)."""
    T = np.array([izq] + list(T0) + [der], float); L = []
    for l in range(n):
        Tn = T.copy()
        for i in range(1, len(T) - 1):
            Tn[i] = T[i] + lam * (T[i + 1] - 2 * T[i] + T[i - 1])
            L.append(rf"{nombre}_{{{i}}}^{{{l+1}}}&={num(T[i],d)}+{num(lam,6)}\left[{num(T[i+1],d)}-2({num(T[i],d)})+{num(T[i-1],d)}\right]={num(Tn[i],d)}")
        T = Tn
    return r"\[\begin{aligned}" + r"\\ ".join(L) + r"\end{aligned}\]", T[1:-1]

# ================================================================== BÁSICO
# 1. Chapra 30.3 a (primeros pasos con Δt = 0.05)
k1 = 0.835; lam1 = k1 * 0.05 / 4
txt1, T1 = pasos_explicito([0, 0, 0, 0], lam1, 2, 100, 50)
nod, L1, g1 = operador(4, ("D", lambda t: 100), ("D", lambda t: 50), 2)
R1 = parabolica("explicito", np.zeros(4), k1 * 0.1 / 4, 0.1, 1, L1, g1)
assert np.allclose(R1[1], [2.0875, 0, 0, 1.04375])
ej("Chapra 30.3 a (primeros pasos)",
r"""
Considere """ + BARRA + r""". Con el método explícito
""" + EXPL + r"""
a) calcule $\lambda$ para $\Delta t=0.05$ s y verifique que el método es estable;

b) calcule a mano la temperatura de los cuatro nodos interiores en $t=0.05$ s y en $t=0.1$ s;

c) compare los valores en $t=0.1$ s con los que se obtienen con un solo paso de $\Delta t=0.1$ s, que son $T_1=2.0875$, $T_2=0$, $T_3=0$ y $T_4=1.04375$.
""", CH + "problema 30.3, inciso a), p. 689 (ejemplo 30.1, p. 680; aquí se piden los dos primeros pasos).",
r"""
a) $\lambda=\dfrac{0.835(0.05)}{2^2}=""" + num(lam1, 7) + r"""\le\dfrac12$: el método es estable.

b) Primer paso ($t=0.05$ s) y segundo paso ($t=0.1$ s):""" + txt1 + r"""
c) Con $\Delta t=0.05$ s el calor ya llegó en $t=0.1$ s a los nodos 2 y 3 (en dos pasos la información avanza dos nodos), mientras que con un solo paso de $0.1$ s esos nodos siguen en cero. Los nodos 1 y 4 dan valores muy parecidos (""" + num(T1[0], 4) + r" frente a 2.0875 y " + num(T1[3], 4) + r""" frente a 1.04375). Con el paso menor el error de truncamiento temporal, $O(\Delta t)$, es menor.
""")

# 2. Estabilidad del método explícito
casos2 = [("Burden 5a", 1, 0.4, 0.1), ("Burden 5a", 1, 0.4, 0.05), ("Burden 5b", 1, np.pi / 10, 0.05),
          ("Burden 6a", 4 / np.pi ** 2, 0.2, 0.04), ("Burden 6b", 1 / np.pi ** 2, 0.1, 0.04)]
lam2 = [a * k / h ** 2 for _, a, h, k in casos2]
dt735 = 0.735 * 4 / 0.835
ej("Burden 12.2 estabilidad",
r"""
Para la ecuación $\dfrac{\partial u}{\partial t}=\alpha^2\dfrac{\partial^2u}{\partial x^2}$ el método explícito (diferencias hacia adelante en $t$) es estable si $\lambda=\alpha^2k/h^2\le\frac12$, donde $h$ es el paso en $x$ y $k$ el paso en $t$. Calcule $\lambda$ y diga si el método es estable en cada caso:

a) $\alpha^2=1$, $h=0.4$, $k=0.1$; \ b) $\alpha^2=1$, $h=0.4$, $k=0.05$; \ c) $\alpha^2=1$, $h=\pi/10$, $k=0.05$;

d) $\alpha^2=4/\pi^2$, $h=0.2$, $k=0.04$; \ e) $\alpha^2=1/\pi^2$, $h=0.1$, $k=0.04$.

f) Para la barra de aluminio de Chapra y Canale ($k=0.835$ cm$^2$/s, $\Delta x=2$ cm), ¿cuál es el mayor $\Delta t$ estable? ¿Qué $\Delta t$ corresponde a $\lambda=0.735$, el valor con que el libro ilustra la inestabilidad?
""", BU + "ejercicios 5 y 6 del conjunto 12.2, pp. 736--737 (solo el cálculo de $\\lambda$), y " + CH + "ecuación 30.6 y figura 30.5, p. 681.",
r"""
\[
\begin{array}{cccccc} & \alpha^2 & h & k & \lambda=\alpha^2k/h^2 & \text{¿estable?}\\ \hline
""" + r"\\ ".join(f"{'abcde'[n]}) & {num(a,4) if n < 3 else ('4/\\pi^2' if n == 3 else '1/\\pi^2')} & {num(h,4) if n != 2 else '\\pi/10'} & {num(k,2)} & {num(lam2[n],4)} & {'sí' if lam2[n] <= 0.5 else 'no'}"
              for n, (_, a, h, k) in enumerate(casos2)) + r"""
\end{array}
\]
En c) $\lambda$ supera $1/2$ por muy poco: el método es inestable en teoría, pero el crecimiento de los errores es tan lento que en pocos pasos casi no se nota. En a) el error crece rápido y la solución pierde sentido.

f) $\Delta t\le\dfrac12\dfrac{(\Delta x)^2}{k}=\dfrac{4}{2(0.835)}=""" + num(2 / 0.835, 4) + r"""$ s. Con $\lambda=0.735$, $\Delta t=\dfrac{0.735(4)}{0.835}=""" + num(dt735, 3) + r"""$ s, mayor que el límite: la solución oscila con amplitud creciente (figura 30.5 del libro).
""")
assert [l <= 0.5 for l in lam2] == [False, True, False, True, True]

# 3. Burden 12.2 ej. 2 (implícito)
def burden(met, a2, l, m, f0, k, N):
    h = l / m; lam = a2 * k / h ** 2; nod, L, g = operador(m - 1, ("D", Z), ("D", Z), h)
    x = h * np.arange(1, m); return x, lam, parabolica(met, f0(x), lam, k, N, L, g)
x3, lam3, R3 = burden("implicito", 1 / 16, 1, 3, lambda x: 2 * np.sin(2 * np.pi * x), 0.05, 2)
ex3 = lambda t: 2 * np.exp(-np.pi ** 2 / 4 * t) * np.sin(2 * np.pi * x3)
A3 = np.array([[1 + 2 * lam3, -lam3], [-lam3, 1 + 2 * lam3]])
ej("Burden 12.2 ej. 2",
r"""
Aproxime la solución de
\[
\frac{\partial u}{\partial t}-\frac1{16}\frac{\partial^2u}{\partial x^2}=0,\qquad 0<x<1,\ t>0;\qquad u(0,t)=u(1,t)=0,\qquad u(x,0)=2\sin2\pi x,
\]
con el método implícito (diferencias hacia atrás en $t$),
""" + IMPL.replace("T", "w") + r"""
usando $h=1/3$ y $k=0.05$ hasta $t=0.1$ (dos pasos). Compare con la solución exacta,
\[
u(x,t)=2e^{-(\pi^2/4)t}\sin2\pi x .
\]
""", BU + "ejercicio 2 del conjunto 12.2, p. 736.",
r"""
$\lambda=\dfrac{(1/16)(0.05)}{(1/3)^2}=""" + num(lam3, 6) + r"""$. Los nodos interiores son $x_1=1/3$ y $x_2=2/3$, con $w_1^0=2\sin(2\pi/3)=""" + num(2 * np.sin(2 * np.pi / 3), 6) + r"$ y $w_2^0=" + num(2 * np.sin(4 * np.pi / 3), 6) + r"""$. En cada paso se resuelve
\[
""" + bmat(A3, 6) + r"\begin{bmatrix}w_1^{l+1}\\ w_2^{l+1}\end{bmatrix}=\begin{bmatrix}w_1^{l}\\ w_2^{l}\end{bmatrix}" + r"""
\]
(los extremos valen cero).
""" + tabla([("t", [0.05, 0.1]), ("w_1", [R3[1][0], R3[2][0]]), (r"u(1/3,t)", [ex3(.05)[0], ex3(.1)[0]]), ("w_2", [R3[1][1], R3[2][1]]), (r"u(2/3,t)", [ex3(.05)[1], ex3(.1)[1]])], d=6) + r"""
Por la antisimetría del dato inicial respecto a $x=1/2$, $w_2=-w_1$, y el sistema se reduce a $(1+3\lambda)w_1^{l+1}=w_1^l$. El método implícito es estable, pero su error en el tiempo es $O(k)$: con $k=0.05$ el error es de algunos centésimos.
""")

# 4. Burden 12.2 ej. 4 (Crank-Nicolson)
x4, lam4, R4 = burden("cn", 1 / 16, 1, 3, lambda x: 2 * np.sin(2 * np.pi * x), 0.05, 2)
ej("Burden 12.2 ej. 4",
r"""
Aproxime la solución de
\[
\frac{\partial u}{\partial t}-\frac1{16}\frac{\partial^2u}{\partial x^2}=0,\qquad 0<x<1,\ t>0;\qquad u(0,t)=u(1,t)=0,\qquad u(x,0)=2\sin2\pi x,
\]
con el método de Crank-Nicolson,
""" + CN.replace("T", "w") + r"""
usando $h=1/3$ y $k=0.05$ hasta $t=0.1$. Compare con la solución exacta,
\[
u(x,t)=2e^{-(\pi^2/4)t}\sin2\pi x ,
\]
y con el método implícito simple, que da $w(1/3,\,0.1)=""" + num(R3[2][0], 6) + r"""$.
""", BU + "ejercicio 4 del conjunto 12.2, p. 736.",
r"""
$\lambda=""" + num(lam4, 6) + r"""$. Con los extremos en cero, el sistema de cada paso es
\[
""" + bmat(np.array([[2 * (1 + lam4), -lam4], [-lam4, 2 * (1 + lam4)]]), 6) + r"\begin{bmatrix}w_1^{l+1}\\ w_2^{l+1}\end{bmatrix}=" + bmat(np.array([[2 * (1 - lam4), lam4], [lam4, 2 * (1 - lam4)]]), 6) + r"""\begin{bmatrix}w_1^{l}\\ w_2^{l}\end{bmatrix}.
\]
""" + tabla([("t", [0.05, 0.1]), ("w_1", [R4[1][0], R4[2][0]]), (r"u(1/3,t)", [ex3(.05)[0], ex3(.1)[0]]), (r"|E|", [sig(abs(R4[1][0] - ex3(.05)[0]), 3), sig(abs(R4[2][0] - ex3(.1)[0]), 3)])], d=6) + r"""
($w_2=-w_1$ por antisimetría). En $t=0.1$ el error de Crank-Nicolson es $""" + sig(abs(R4[2][0] - ex3(.1)[0]), 3) + r"""$, apenas menor que el del implícito simple ($""" + sig(abs(R3[2][0] - ex3(.1)[0]), 3) + r"""$). Crank-Nicolson es de segundo orden en el tiempo, pero aquí casi todo el error es espacial: con $h=1/3$ hay solo dos nodos interiores para representar una onda senoidal completa, y ese error es el mismo en los dos métodos.
""")

# 5. Burden 12.2 ej. 1 (implícito) y 6. ej. 3 (Crank-Nicolson)
f5 = lambda x: np.sin(np.pi / 2 * x)
x5, lam5, R5 = burden("implicito", 1, 2, 4, f5, 0.05, 2)
x6, lam6, R6 = burden("cn", 1, 2, 4, f5, 0.05, 2)
ex5 = lambda t: np.exp(-np.pi ** 2 / 4 * t) * np.sin(np.pi / 2 * x5)
for a, b in [(R5[1][1], 0.895129), (R5[2][0], 0.566574), (R6[1][0], 0.628848), (R6[2][1], 0.790901)]:
    cerca(a, b, 6e-7)
ENUN5 = r"""
\[
\frac{\partial u}{\partial t}-\frac{\partial^2u}{\partial x^2}=0,\qquad 0<x<2,\ t>0;\qquad u(0,t)=u(2,t)=0,\qquad u(x,0)=\sin\frac\pi2x,
\]"""
ej("Burden 12.2 ej. 1",
r"""
Aproxime la solución de""" + ENUN5 + r"""
con el método implícito (diferencias hacia atrás) usando $m=4$ subintervalos en $x$ y $N=2$ pasos hasta $T=0.1$. Escriba el sistema tridiagonal del primer paso, resuélvalo y compare con la solución exacta $u(x,t)=e^{-(\pi^2/4)t}\sin\frac\pi2x$.
""", BU + "ejercicio 1 del conjunto 12.2, p. 736.",
r"""
$h=2/4=0.5$, $k=0.1/2=0.05$, $\lambda=k/h^2=""" + num(lam5, 4) + r"""$. Nodos interiores $x=0.5,1,1.5$, con $w^0=""" + vec_t(f5(x5)) + r"""$. Primer paso:
\[
""" + bmat(np.eye(3) * (1 + 2 * lam5) - lam5 * (np.eye(3, k=1) + np.eye(3, k=-1)), 2) + r"\begin{bmatrix}w_1^1\\ w_2^1\\ w_3^1\end{bmatrix}=" + vec(f5(x5), 6) + r"""
\]
""" + tabla([("x", list(x5) * 2), ("t", [0.05] * 3 + [0.1] * 3), ("w", list(R5[1]) + list(R5[2])), (r"u\ \text{exacta}", list(ex5(.05)) + list(ex5(.1)))], d=6) + r"""
Los resultados coinciden con los del libro. (En la respuesta del libro, el valor exacto en $(0.5,\,0.05)$ aparece como 0.652037; el correcto es """ + num(ex5(.05)[0], 6) + r""", igual al de $x=1.5$ por simetría.)
""")
ej("Burden 12.2 ej. 3",
r"""
Aproxime la solución de""" + ENUN5 + r"""
con el método de Crank-Nicolson usando $m=4$ y $N=2$ pasos hasta $T=0.1$. Escriba el sistema del primer paso, resuélvalo y compare con la solución exacta $u(x,t)=e^{-(\pi^2/4)t}\sin\frac\pi2x$ y con el método implícito simple, que da $w(1,\,0.1)=""" + num(R5[2][1], 6) + r"""$.
""", BU + "ejercicio 3 del conjunto 12.2, p. 736.",
r"""
$\lambda=""" + num(lam6, 4) + r"""$. Primer paso (lado derecho con los valores iniciales):
\[
""" + bmat(np.eye(3) * 2 * (1 + lam6) - lam6 * (np.eye(3, k=1) + np.eye(3, k=-1)), 2) + r"\begin{bmatrix}w_1^1\\ w_2^1\\ w_3^1\end{bmatrix}=" + vec((np.eye(3) * 2 * (1 - lam6) + lam6 * (np.eye(3, k=1) + np.eye(3, k=-1))) @ f5(x5), 6) + r"""
\]
""" + tabla([("x", list(x6) * 2), ("t", [0.05] * 3 + [0.1] * 3), ("w", list(R6[1]) + list(R6[2])), (r"u\ \text{exacta}", list(ex5(.05)) + list(ex5(.1))),
             (r"|E|", [sig(abs(a - b), 3) for a, b in zip(list(R6[1]) + list(R6[2]), list(ex5(.05)) + list(ex5(.1)))])], d=6) + r"""
Coinciden con la respuesta del libro. Aquí Crank-Nicolson da un error del mismo orden que el implícito: con $h=0.5$ domina el error espacial, $O(h^2)$, que es igual en los dos métodos; la ventaja de Crank-Nicolson en el tiempo se nota cuando $h$ es pequeño.
""")

# ================================================================== INTERMEDIO
# 7. Chapra 30.2: extremos con derivada conocida
lam7 = 0.835 * 0.1 / 4
nod7, L7, g7 = operador(4, ("N", 1.0), ("N", 0.0), 2)
R7 = parabolica("explicito", 50 * np.ones(6), lam7, 0.1, 300, L7, g7)
trap = lambda v, dx: dx * (v.sum() - (v[0] + v[-1]) / 2) / (dx * (len(v) - 1))
med7 = [trap(R7[n], 2) for n in (0, 100, 200, 300)]
pend7 = (med7[3] - med7[1]) / 20
cerca(pend7, -0.0835, 1e-9)
ej("Chapra 30.2 (derivada en los extremos)",
r"""
Una barra delgada y aislada lateralmente de 10 cm, de aluminio ($k=0.835$ cm$^2$/s), está inicialmente a 50~°C. En los extremos no se fija la temperatura sino la derivada: $\partial T/\partial x=1$~°C/cm en $x=0$ y $\partial T/\partial x=0$ en $x=10$ cm. Use el método explícito con $\Delta x=2$ cm y $\Delta t=0.1$ s (seis nodos, $x=0,2,\dots,10$, todos incógnita).

a) Con un nodo imaginario fuera de cada extremo, deduzca las ecuaciones de los nodos $i=0$ e $i=5$.

b) Calcule a mano las temperaturas de los seis nodos en $t=0.1$ s y en $t=0.2$ s.

c) Con un programa, avance hasta $t=30$ s. ¿Qué le pasa a la temperatura media de la barra? Interprete el resultado físicamente.
""", CH + "problema 30.2, p. 689 (ejemplo 30.1, p. 680; derivada en la frontera, sección 30.2.2, p. 681).",
r"""
a) $\lambda=0.835(0.1)/2^2=""" + num(lam7, 6) + r"""$. En $x=0$ la diferencia centrada $\dfrac{T_1-T_{-1}}{2\Delta x}=1$ da $T_{-1}=T_1-2\Delta x(1)=T_1-4$; en $x=10$, $T_6=T_4$. Al sustituir en la fórmula explícita:
\[
T_0^{l+1}=T_0^l+\lambda\left(2T_1^l-2T_0^l-4\right),\qquad T_5^{l+1}=T_5^l+\lambda\left(2T_4^l-2T_5^l\right).
\]
b) Con $T_i^0=50$ solo cambia el nodo 0 en el primer paso: $T_0^1=50+\lambda(100-100-4)=""" + num(R7[1][0], 6) + r"""$; los demás siguen en 50. En el segundo paso:
""" + tabla([("i", list(range(6))), ("x", [0, 2, 4, 6, 8, 10]), ("T(0.1)", list(R7[1])), ("T(0.2)", list(R7[2]))], d=6) + r"""
c) Temperaturas a lo largo del tiempo:
""" + tabla([("t\\ (\\text{s})", [0, 10, 20, 30])] + [(f"T_{i}", [R7[n][i] for n in (0, 100, 200, 300)]) for i in range(6)], d=3) + r"""
La pendiente positiva en $x=0$ significa que la barra es más caliente hacia adentro: el flujo $q=-k'\,\partial T/\partial x$ es negativo, es decir, el calor sale de la barra por el extremo izquierdo a ritmo constante, y el extremo derecho está aislado. Por eso no hay estado estacionario: la barra se enfría indefinidamente. Con el promedio por trapecios de los nodos, la temperatura media baja """ + num(-pend7, 4) + r"""~°C/s, que es justo $k\,(\partial T/\partial x)/L=0.835(1)/10=0.0835$~°C/s: el balance de calor de la barra se cumple exactamente en el esquema numérico.
""")

# 8. Chapra 30.4: implícito con el extremo derecho aislado
lam8 = lam7
nod8, L8, g8 = operador(4, ("D", lambda t: 100), ("N", 0.0), 2)
R8 = parabolica("implicito", np.zeros(5), lam8, 0.1, 2, L8, g8)
A8 = np.eye(5) - lam8 * L8
R30_2 = parabolica("implicito", np.zeros(4), lam8, 0.1, 1, *operador(4, ("D", lambda t: 100), ("D", lambda t: 50), 2)[1:])
assert np.allclose(np.round(R30_2[1], 4), [2.0047, 0.0406, 0.0209, 1.0023])
R8b = parabolica("implicito", np.zeros(5), lam8, 0.1, 6000, L8, g8)
ej("Chapra 30.4",
r"""
Repita el ejemplo 30.2 de Chapra y Canale (método implícito simple,
""" + IMPL + r"""
barra de aluminio de 10 cm, $k=0.835$ cm$^2$/s, $\Delta x=2$ cm, $\Delta t=0.1$ s, temperatura inicial 0~°C, $T(0)=100$~°C), pero ahora con el extremo derecho aislado: $\partial T/\partial x=0$ en $x=10$ cm.

a) ¿Cuántas incógnitas hay en cada paso? Escriba el sistema tridiagonal del primer paso.

b) Resuélvalo para $t=0.1$ s y $t=0.2$ s y compare con el ejemplo 30.2, donde $T(10)=50$~°C y en $t=0.1$ s se obtiene $T_1=2.0047$, $T_2=0.0406$, $T_3=0.0209$, $T_4=1.0023$.

c) ¿A qué temperatura tiende la barra cuando $t\to\infty$?
""", CH + "problema 30.4, p. 690 (ejemplo 30.2, p. 683).",
r"""
a) $\lambda=""" + num(lam8, 6) + r"""$. Ahora el nodo $x=10$ también es incógnita: cinco incógnitas, $T_1,\dots,T_5$. Para el nodo 5 se usa el nodo imaginario $T_6=T_4$, de modo que su ecuación es $-2\lambda T_4^{l+1}+(1+2\lambda)T_5^{l+1}=T_5^l$. Primer paso:
""" + tridiag_tex(A8, np.array([lam8 * 100, 0, 0, 0, 0]), d=6) + r"""
b)""" + tabla([("t", [0.1, 0.2]), ("T_1", [R8[1][0], R8[2][0]]), ("T_2", [R8[1][1], R8[2][1]]), ("T_3", [R8[1][2], R8[2][2]]), ("T_4", [R8[1][3], R8[2][3]]), ("T_5", [R8[1][4], R8[2][4]])], d=4) + r"""
Los nodos 1 y 2 casi no cambian respecto al ejemplo 30.2, porque en los primeros instantes solo los afecta el extremo caliente. La diferencia está en la mitad derecha: en el ejemplo 30.2 el borde a 50~°C calentaba el nodo 4 ($T_4=1.0023$) y, a través de él, el nodo 3 ($T_3=0.0209$); ahora ese extremo está aislado y los nodos 3, 4 y 5 quedan prácticamente en cero al comienzo.

c) Con un extremo a 100~°C y el otro aislado, en estado estacionario $T''=0$ con $T(0)=100$ y $T'(10)=0$, es decir, $T=100$~°C en toda la barra. Con Python, después de 600 s el nodo 5 vale """ + num(R8b[-1][4], 2) + r"""~°C.
""")

# 9. Burden 12.2 ej. 5a: explícito estable e inestable
f9 = lambda x: np.sin(2 * np.pi * x)
x9, lam9a, R9a = burden("explicito", 1, 2, 5, f9, 0.1, 5)
_, lam9b, R9b = burden("explicito", 1, 2, 5, f9, 0.05, 10)
cerca(R9a[5][1], 3.035630, 6e-7); cerca(R9a[5][3], 1.876122, 6e-7)
s9 = np.sin(4 * np.pi / 10) ** 2
mu9a = 1 - 4 * lam9a * s9; mu9b = 1 - 4 * lam9b * s9
assert np.allclose(R9a[5], mu9a ** 5 * f9(x9)) and np.allclose(R9b[10], mu9b ** 10 * f9(x9))
ex9 = np.exp(-4 * np.pi ** 2 * 0.5)
ej("Burden 12.2 ej. 5a",
r"""
Use el método explícito (diferencias hacia adelante) para aproximar la solución de
\[
\frac{\partial u}{\partial t}-\frac{\partial^2u}{\partial x^2}=0,\qquad 0<x<2,\ t>0;\qquad u(0,t)=u(2,t)=0,\qquad u(x,0)=\sin2\pi x .
\]
a) Con $h=0.4$ y $k=0.1$ calcule $\lambda$ y el primer paso a mano.

b) Con un programa, obtenga la solución en $t=0.5$ con $k=0.1$ y con $k=0.05$, y compárela con la solución exacta $u(x,t)=e^{-4\pi^2t}\sin2\pi x$.

c) Los valores iniciales en los nodos forman un vector propio de la matriz del método, con valor propio $\mu=1-4\lambda\sin^2(2\pi h/2)$. Use ese hecho para explicar los resultados.
""", BU + "ejercicio 5a del conjunto 12.2, p. 736 (respuesta en p. 855).",
r"""
a) $\lambda=k/h^2=0.1/0.16=""" + num(lam9a, 4) + r""">\frac12$. Nodos interiores $x=0.4,0.8,1.2,1.6$ con $w^0=""" + vec_t(f9(x9)) + r"""$. Por ejemplo,
\[
w_1^1=w_1^0+\lambda(w_2^0-2w_1^0+0)=""" + num(R9a[1][0], 6) + r""",
\]
\[
w^1=""" + vec_t(R9a[1]) + r""".
\]

b) En $t=0.5$ la solución exacta es $e^{-4\pi^2(0.5)}\sin2\pi x\approx""" + sig(ex9, 3) + r"""\sin2\pi x$, prácticamente cero:
""" + tabla([("x", list(x9)), (r"k=0.1", list(R9a[5])), (r"k=0.05", list(R9b[10]))], d=6) + r"""
Con $k=0.1$ ($\lambda=0.625$) el resultado no tiene sentido: crece hasta valores de orden 3 (el libro da $w(0.8,\,0.5)=3.035630$). Con $k=0.05$ ($\lambda=""" + num(lam9b, 4) + r"""\le\frac12$) los valores son del orden de $10^{""" + str(int(np.floor(np.log10(abs(R9b[10]).max())))) + r"""}$ y el libro los reporta como 0.

c) Como $w^0$ es un vector propio, $w^j=\mu^j w^0$. Con $\sin^2(0.4\pi)=""" + num(s9, 6) + r"""$: para $k=0.1$, $\mu=""" + num(mu9a, 4) + r"""$ y $|\mu|>1$, así que el vector se amplifica y cambia de signo en cada paso ($\mu^5=""" + num(mu9a ** 5, 4) + r"""$). Para $k=0.05$, $\mu=""" + num(mu9b, 4) + r"""$, que amortigua. El método es estable si $|\mu|\le1$ para todos los modos, lo que exige $\lambda\le\frac12$.
""")

# 10. Burden 12.2 ej. 7a y 9a: implícito y Crank-Nicolson con λ = 0.625
_, _, R10i = burden("implicito", 1, 2, 5, f9, 0.1, 5)
_, _, R10c = burden("cn", 1, 2, 5, f9, 0.1, 5)
cerca(R10i[5][1], -0.00258, 6e-6); cerca(R10c[5][1], 8.2e-7, 6e-8)
mui = 1 / (1 + 4 * lam9a * s9); muc = (1 - 2 * lam9a * s9) / (1 + 2 * lam9a * s9); mue = np.exp(-4 * np.pi ** 2 * 0.1)
assert np.allclose(R10i[5], mui ** 5 * f9(x9)) and np.allclose(R10c[5], muc ** 5 * f9(x9))
ej("Burden 12.2 ej. 7a y 9a",
r"""
Repita el problema $u_t=u_{xx}$, $0<x<2$, $u(0,t)=u(2,t)=0$, $u(x,0)=\sin2\pi x$, con $h=0.4$ y $k=0.1$ ($\lambda=0.625$), pero ahora con el método implícito simple y con el de Crank-Nicolson.

a) Calcule el primer paso de ambos métodos.

b) Obtenga la solución en $t=0.5$ y compárela con la exacta, $u=e^{-4\pi^2t}\sin2\pi x\approx0$, y con la del método explícito, que con este $\lambda$ crece sin control.

c) El factor por paso de este modo es $\dfrac{1}{1+4\lambda s}$ en el implícito y $\dfrac{1-2\lambda s}{1+2\lambda s}$ en Crank-Nicolson, con $s=\sin^2(0.4\pi)$. Calcúlelos y compárelos con el factor exacto $e^{-4\pi^2k}$.
""", BU + "ejercicios 7a y 9a del conjunto 12.2, p. 737 (respuestas en pp. 855--856).",
r"""
a) Nodos $x=0.4,0.8,1.2,1.6$ y $B=\operatorname{tridiag}(-1,2,-1)$:
\[
\text{implícito: }(I+\lambda B)\,w^1=w^0,\qquad \text{Crank-Nicolson: }(2I+\lambda B)\,w^1=(2I-\lambda B)\,w^0 .
\]
\[
w^1_{\text{impl}}=""" + vec_t(R10i[1]) + r""",
\]
\[
w^1_{\text{CN}}=""" + vec_t(R10c[1]) + r""".
\]
b)""" + tabla([("x", list(x9)), (r"\text{implícito}", [sig(v, 4) for v in R10i[5]]), (r"\text{Crank-Nicolson}", [sig(v, 3) for v in R10c[5]])]) + r"""
Los dos métodos son estables y sus resultados son pequeños, como la solución exacta (del orden de $10^{-9}$). Coinciden con el libro: $-0.00258$ y $8.2\times10^{-7}$ en $x=0.8$.

c) $s=""" + num(s9, 6) + r"""$: implícito $""" + num(mui, 4) + r"""$, Crank-Nicolson $""" + num(muc, 4) + r"""$, exacto $""" + sig(mue, 4) + r"""$. El implícito amortigua demasiado poco este modo de alta frecuencia y por eso su error es el mayor. Crank-Nicolson lo amortigua más, pero con un factor negativo: la solución cambia de signo en cada paso (oscilación amortiguada), algo que la solución exacta no hace. Ninguno de los dos es inestable, pero con un $\lambda$ grande la precisión para modos rápidos es pobre.
""")

# 11. Chapra 30.1: método del punto medio
def punto_medio(T, lam, L, g, pasos):
    res = [np.array(T, float)]
    for _ in range(pasos):
        T = res[-1]; Tm = T + lam / 2 * (L @ T + g(0)); res.append(T + lam * (L @ Tm + g(0)))
    return res
nod11, L11, g11 = operador(4, ("D", lambda t: 100), ("D", lambda t: 50), 2)
R11 = punto_medio(np.zeros(4), lam7, L11, g11, 100)
E11 = parabolica("explicito", np.zeros(4), lam7, 0.1, 100, L11, g11)
Tm11 = 0 + lam7 / 2 * (L11 @ np.zeros(4) + g11(0))
ej("Chapra 30.1 (punto medio)",
r"""
En el método de líneas, la ecuación de calor de la barra del ejemplo 30.1 de Chapra y Canale (10 cm, $k=0.835$ cm$^2$/s, $\Delta x=2$ cm, temperatura inicial 0~°C, $T(0)=100$~°C, $T(10)=50$~°C) se escribe como un sistema de EDO para los nodos interiores:
\[
\frac{dT_i}{dt}=\frac{k}{(\Delta x)^2}\left(T_{i+1}-2T_i+T_{i-1}\right),\qquad i=1,\dots,4 .
\]
El método explícito del ejemplo 30.1 es el método de Euler aplicado a este sistema.

a) Resuelva el sistema con el método del punto medio y $\Delta t=0.1$ s: calcule a mano el paso a $t=0.1$ s.

b) Con un programa, calcule $T(2,\,10)$ y compárelo con el método explícito y con la solución analítica, $T(2,\,10)=64.8018$.
""", CH + "problema 30.1, p. 689 (ejemplo 30.1, p. 680; método de líneas, sección 30.2.3, p. 681).",
r"""
a) Con $\lambda=k\Delta t/\Delta x^2=""" + num(lam7, 6) + r"""$, el punto medio da primero los valores en $t=0.05$:
\[
T_i^{1/2}=T_i^0+\frac\lambda2\left(T_{i+1}^0-2T_i^0+T_{i-1}^0\right)\ \Rightarrow\ T^{1/2}=""" + vec_t(Tm11) + r""",
\]
y luego usa la pendiente en ese punto: $T_i^1=T_i^0+\lambda\left(T_{i+1}^{1/2}-2T_i^{1/2}+T_{i-1}^{1/2}\right)$:
\[
T^1=""" + vec_t(R11[1]) + r""".
\]
A diferencia del método explícito ($T^1=(2.0875,\ 0,\ 0,\ 1.04375)$), en un paso el calor ya llega a los nodos 2 y 3, y los nodos 1 y 4 reciben algo menos, porque la pendiente se evalúa a mitad del paso, cuando ya se calentaron.

b) $T(2,\,10)$: punto medio """ + num(R11[100][0], 4) + r""", explícito """ + num(E11[100][0], 4) + r""", analítico 64.8018. El punto medio da prácticamente el valor al que tienden todos los métodos con $\Delta x=2$ cm cuando $\Delta t\to0$ (64.73, tabla 30.1): su error en el tiempo, $O(\Delta t^2)$, ya es despreciable y la diferencia con el valor analítico es error espacial. El explícito, de primer orden en el tiempo, conserva un error temporal de algo más de una décima. El punto medio es de segundo orden en $t$, pero su región de estabilidad sobre el eje real negativo es la misma que la de Euler, así que también exige $\lambda\le\frac12$.
""")

# 12. Chapra figura 30.5: inestabilidad con λ = 0.735
R12 = parabolica("explicito", np.zeros(4), 0.735, dt735, 12, L11, g11)
ej("Chapra figura 30.5 (inestabilidad)",
r"""
La figura 30.5 de Chapra y Canale muestra la solución del ejemplo 30.1 (barra de aluminio de 10 cm, $k=0.835$ cm$^2$/s, $\Delta x=2$ cm, temperatura inicial 0~°C, $T(0)=100$~°C, $T(10)=50$~°C) con el método explícito y $\lambda=0.735$.

a) ¿Qué $\Delta t$ corresponde a ese $\lambda$?

b) Calcule a mano los dos primeros pasos.

c) Con un programa, avance doce pasos y describa el comportamiento del nodo $x=2$ cm. ¿Por qué ocurre?
""", CH + "figura 30.5 y ecuación 30.6, p. 681 (ejemplo 30.1, p. 680).",
r"""
a) $\Delta t=\lambda(\Delta x)^2/k=0.735(4)/0.835=""" + num(dt735, 3) + r"""$ s.

b) $T^1_i=T^0_i+0.735\left(T^0_{i+1}-2T^0_i+T^0_{i-1}\right)$:
\[
T^1=""" + vec_t(R12[1], 4) + r""",\qquad T^2=""" + vec_t(R12[2], 4) + r""".
\]
c)""" + tabla([("l", list(range(1, 13))), ("T_1^l", [R12[n][0] for n in range(1, 13)])], d=2) + r"""
El nodo 1 sube por encima de 100~°C (la temperatura máxima en la barra), luego baja y oscila con amplitud creciente: la solución pierde sentido físico. Con $\lambda>\frac12$ el coeficiente de $T_i^l$ en la fórmula explícita, $1-2\lambda=""" + num(1 - 2 * 0.735, 2) + r"""$, es negativo, y el modo de mayor frecuencia de la malla se amplifica en cada paso por el factor $1-4\lambda\sin^2(4\pi/10)=""" + num(1 - 4 * 0.735 * np.sin(0.4 * np.pi) ** 2, 4) + r"""$, de valor absoluto mayor que 1.
""")

# ================================================================== AVANZADO
# 13. Chapra 30.3: explícito con Δt = 0.05 y Heun con Δt = 0.001 como referencia
def heun(T, lam, L, g, pasos):
    T = np.array(T, float)
    for _ in range(pasos):
        k1 = L @ T + g(0); Tp = T + lam * k1; T = T + lam / 2 * (k1 + L @ Tp + g(0))
    return T
E13a = parabolica("explicito", np.zeros(4), 0.835 * 0.1 / 4, 0.1, 2, L11, g11)[2]
E13b = parabolica("explicito", np.zeros(4), 0.835 * 0.05 / 4, 0.05, 4, L11, g11)[4]
H13 = heun(np.zeros(4), 0.835 * 0.001 / 4, L11, g11, 200)
H13b = heun(np.zeros(4), 0.835 * 0.0005 / 4, L11, g11, 400)
assert np.allclose(np.round(E13a, 4), [4.0878, 0.0436, 0.0218, 2.0439])
er13a = abs((H13 - E13a) / H13) * 100; er13b = abs((H13 - E13b) / H13) * 100
ej("Chapra 30.3",
r"""
Para la barra del ejemplo 30.1 de Chapra y Canale (aluminio, 10 cm, $k=0.835$ cm$^2$/s, $\Delta x=2$ cm, temperatura inicial 0~°C, $T(0)=100$~°C y $T(10)=50$~°C):

a) Use el método explícito con $\Delta t=0.05$ s hasta $t=0.2$ s y compare con el resultado del ejemplo 30.1 ($\Delta t=0.1$ s), que en $t=0.2$ s da $T=(4.0878,\ 0.043577,\ 0.021788,\ 2.0439)$.

b) Escriba la ecuación como un sistema de EDO (método de líneas) y resuélvalo con el método de Heun sin iteración del corrector y $\Delta t=0.001$ s. Tome ese resultado como valor verdadero y calcule el error relativo porcentual de los dos cálculos explícitos en cada nodo.

c) ¿Por qué el error relativo es tan grande en los nodos 2 y 3?
""", CH + "problema 30.3, pp. 689--690 (ejemplo 30.1, p. 680).",
r"""
a) Con $\Delta t=0.05$ s, $\lambda=""" + num(0.835 * 0.05 / 4, 7) + r"""$ y se hacen cuatro pasos.

b) Heun: $\mathbf k_1=\mathbf f(\mathbf T^l)$, $\mathbf T^0_{l+1}=\mathbf T^l+\Delta t\,\mathbf k_1$, $\mathbf T^{l+1}=\mathbf T^l+\frac{\Delta t}2\left[\mathbf k_1+\mathbf f(\mathbf T^0_{l+1})\right]$, con $f_i=\frac{k}{\Delta x^2}(T_{i+1}-2T_i+T_{i-1})$; son 200 pasos.
""" + tabla([("x", [2, 4, 6, 8]), (r"\Delta t=0.1", list(E13a)), (r"\Delta t=0.05", list(E13b)), (r"\text{Heun}", list(H13)),
             (r"\varepsilon_t\ (\%)\ \Delta t=0.1", [num(v, 2) for v in er13a]), (r"\varepsilon_t\ (\%)\ \Delta t=0.05", [num(v, 2) for v in er13b])], d=6) + r"""
(Con Heun y $\Delta t=0.0005$ los valores cambian menos de $""" + sig(abs(H13b - H13).max(), 1) + r"""$: la referencia es confiable.) Al reducir $\Delta t$ a la mitad, el error en los nodos 1 y 4 baja aproximadamente a la mitad, como corresponde a un método de primer orden en el tiempo.

c) En $t=0.2$ s el calor apenas empieza a llegar a los nodos 2 y 3: sus temperaturas verdaderas son muy pequeñas y cualquier error absoluto es grande en términos relativos. Además, el método explícito solo propaga la información un nodo por paso; con $\Delta t=0.1$ el nodo 2 recibe calor por primera vez en el segundo paso, cuando en la realidad (y en Heun) empezó a calentarse desde el primer instante.
""")

# 14. Chapra ej. 30.4 y tabla 30.1: comparación con la solución analítica
def serie(x, t, L, Tb, k, n=200):
    s = Tb * x / L
    for j in range(1, n + 1):
        s += 2 * Tb / (j * np.pi) * (-1) ** j * np.sin(j * np.pi * x / L) * np.exp(-j * j * np.pi ** 2 * k * t / L ** 2)
    return s
an14 = serie(2, 10, 10, 50, 0.835) + serie(8, 10, 10, 100, 0.835)
cerca(an14, 64.8018, 6e-5)
nterm = next(n for n in range(1, 50) if abs(serie(2, 10, 10, 50, 0.835, n) + serie(8, 10, 10, 100, 0.835, n) - an14) < 5e-5)
libro14 = {"explicito": [208.75, -9.13, 67.12, 65.91, 65.33, 64.97], "implicito": [53.01, 58.49, 62.22, 63.49, 64.12, 64.49],
           "cn": [79.77, 64.79, 64.87, 64.77, 64.74, 64.73]}
dts14 = [10, 5, 2, 1, 0.5, 0.2]
T14 = {m: [parabolica(m, np.zeros(4), 0.835 * dt / 4, dt, round(10 / dt), L11, g11)[-1][0] for dt in dts14] for m in libro14}
for m in libro14:
    assert np.allclose(T14[m], libro14[m], atol=0.006), m
ej("Chapra ej. 30.4 y tabla 30.1",
r"""
La ecuación de calor $\partial T/\partial t=k\,\partial^2T/\partial x^2$ en una barra de longitud $L$, inicialmente a 0~°C, con $T(0,t)=0$ y $T(L,t)=\bar T$ tiene la solución
\[
T(x,t)=\bar T\,\frac xL+\sum_{n=1}^{\infty}\frac{2\bar T}{n\pi}(-1)^n\sin\left(\frac{n\pi x}L\right)\exp\left(-\frac{n^2\pi^2kt}{L^2}\right).
\]
a) Use superposición para obtener la solución de la barra de los ejemplos 30.1 a 30.3 de Chapra y Canale ($L=10$ cm, $k=0.835$ cm$^2$/s, $T(0)=100$~°C, $T(10)=50$~°C, inicialmente a 0~°C) y calcule $T(2,\,10)$. ¿Cuántos términos de la serie se necesitan?

b) Con un programa, calcule $T(2,\,10)$ con los métodos explícito, implícito simple y Crank-Nicolson, con $\Delta x=2$ cm y $\Delta t=10,\ 5,\ 2,\ 1,\ 0.5$ y $0.2$ s.

c) Analice los resultados: estabilidad, orden de cada método y por qué ninguno converge al valor analítico cuando $\Delta t\to0$.
""", CH + "ejemplo 30.4, tabla 30.1 y ecuación 30.17, pp. 685--686 (la ecuación 30.17 del libro escribe la suma desde $n=0$; el término $n=0$ no está definido y la suma empieza en $n=1$).",
r"""
a) La ecuación es lineal: $T=T_A+T_B$, donde $T_A$ tiene $T_A(0)=0$, $T_A(10)=50$ (la fórmula con $\bar T=50$) y $T_B$ tiene $T_B(0)=100$, $T_B(10)=0$, que es la misma fórmula con $\bar T=100$ evaluada en $L-x$. Así,
\[
T(2,\,10)=T_A(2,\,10;\,\bar T=50)+T_A(8,\,10;\,\bar T=100)=""" + num(an14, 4) + r""".
\]
Los términos decaen como $e^{-n^2\pi^2kt/L^2}=e^{-""" + num(np.pi ** 2 * 0.835 * 10 / 100, 4) + r"""\,n^2}$: con """ + str(nterm) + r""" términos el resultado ya no cambia en el cuarto decimal.

b)""" + tabla([(r"\Delta t", dts14), (r"\lambda", [num(0.835 * d / 4, 6) for d in dts14]), (r"\text{Explícito}", [num(v, 2) for v in T14["explicito"]]),
              (r"\text{Implícito}", [num(v, 2) for v in T14["implicito"]]), (r"\text{Crank-Nicolson}", [num(v, 2) for v in T14["cn"]])]) + r"""
Coinciden con la tabla 30.1 del libro.

c) El explícito es inestable cuando $\lambda>\frac12$ ($\Delta t=10$ y $5$ s) y da resultados absurdos; los implícitos son estables con cualquier $\Delta t$. El implícito simple, de primer orden en el tiempo, se acerca lentamente y por debajo; Crank-Nicolson, de segundo orden, da resultados aceptables desde $\Delta t=5$ s. Cuando $\Delta t\to0$ los tres tienden a 64.73 y no a """ + num(an14, 2) + r""": queda el error espacial de $\Delta x=2$ cm, que solo disminuye si también se refina la malla en $x$.
""")

# 15. Burden 12.2 ej. 15 y 16: fuente F(x)
x15 = 0.1 * np.arange(1, 10); nod15, L15, g15 = operador(9, ("D", Z), ("D", Z), 0.1)
u15 = lambda x, t: np.exp(-np.pi ** 2 * t) * np.sin(np.pi * x) + x * (1 - x)
f15 = lambda x: np.sin(np.pi * x) + x * (1 - x)
F15 = lambda t: 0.01 * 2 * np.ones(9)
R15i = parabolica("implicito", f15(x15), 1.0, 0.01, 25, L15, g15, fuente=F15)
R15c = parabolica("cn", f15(x15), 1.0, 0.01, 25, L15, g15, fuente=F15)
e15i = abs(R15i[-1] - u15(x15, 0.25)).max(); e15c = abs(R15c[-1] - u15(x15, 0.25)).max()
assert e15c < e15i
ej("Burden 12.2 ej. 15 y 16",
r"""
Considere la ecuación de calor con una fuente que depende de $x$:
\[
\frac{\partial u}{\partial t}-\frac{\partial^2u}{\partial x^2}=F(x),\qquad 0<x<l,\ t>0;\qquad u(0,t)=u(l,t)=0,\qquad u(x,0)=f(x).
\]
a) Modifique las ecuaciones de los métodos implícito simple y de Crank-Nicolson para incluir $F(x)$.

b) Aplíquelas, con un programa, a $F(x)=2$, $l=1$, $f(x)=\sin\pi x+x(1-x)$, $h=0.1$ y $k=0.01$, y compare en $t=0.25$ con la solución exacta $u(x,t)=e^{-\pi^2t}\sin\pi x+x(1-x)$.

c) ¿A qué función tiende $u$ cuando $t\to\infty$? ¿La reproducen los métodos numéricos?
""", BU + "ejercicios 15 y 16 del conjunto 12.2, pp. 737--738.",
r"""
a) Con $\lambda=k/h^2$ y $F_i=F(x_i)$:
\[
\text{implícito:}\quad -\lambda w_{i-1}^{j+1}+(1+2\lambda)w_i^{j+1}-\lambda w_{i+1}^{j+1}=w_i^j+kF_i,
\]
\[
\text{Crank-Nicolson:}\quad -\frac\lambda2 w_{i-1}^{j+1}+(1+\lambda)w_i^{j+1}-\frac\lambda2 w_{i+1}^{j+1}=\frac\lambda2 w_{i-1}^j+(1-\lambda)w_i^j+\frac\lambda2 w_{i+1}^j+kF_i .
\]
La matriz del sistema no cambia; solo se suma $kF_i$ al lado derecho.

b) $\lambda=0.01/0.01=1$, 25 pasos:
""" + tabla([("x", list(x15)), (r"\text{implícito}", list(R15i[-1])), (r"\text{CN}", list(R15c[-1])), (r"u\ \text{exacta}", list(u15(x15, 0.25)))], d=6) + r"""
Error máximo: implícito $""" + sig(e15i, 3) + r"""$, Crank-Nicolson $""" + sig(e15c, 3) + r"""$.

c) La parte transitoria $e^{-\pi^2t}\sin\pi x$ desaparece y $u\to x(1-x)$, que cumple $-u''=2$ con $u(0)=u(1)=0$. Los métodos la reproducen sin error en los nodos: en estado estacionario las ecuaciones se reducen a $-(w_{i+1}-2w_i+w_{i-1})/h^2=2$, y la diferencia centrada es exacta para un polinomio de grado 2.
""")

# 16. Burden 12.2 ej. 13 y 14: valores propios y estabilidad
m16 = 5
def A_expl(lam, m):
    return (1 - 2 * lam) * np.eye(m - 1) + lam * (np.eye(m - 1, k=1) + np.eye(m - 1, k=-1))
mu_f = lambda lam, m: np.array([1 - 4 * lam * np.sin(i * np.pi / (2 * m)) ** 2 for i in range(1, m)])
for lam in (0.3125, 0.625):
    assert np.allclose(np.sort(np.linalg.eigvals(A_expl(lam, m16)).real), np.sort(mu_f(lam, m16)))
ej("Burden 12.2 ej. 13 y 14",
r"""
En el método explícito para $u_t=\alpha^2u_{xx}$ con extremos en cero, $\mathbf w^{(j+1)}=A\mathbf w^{(j)}$, donde $A$ es la matriz tridiagonal de orden $m-1$ con $1-2\lambda$ en la diagonal y $\lambda$ en las dos diagonales vecinas.

a) Demuestre que los valores propios de $A$ son $\mu_i=1-4\lambda\sin^2\left(\dfrac{i\pi}{2m}\right)$, $i=1,\dots,m-1$, con vectores propios $v^{(i)}_j=\sin(ij\pi/m)$.

b) Deduzca la condición de estabilidad del método.

c) En el método implícito, $B\mathbf w^{(j+1)}=\mathbf w^{(j)}$ con $1+2\lambda$ en la diagonal y $-\lambda$ fuera de ella, y los valores propios de $B$ son $1+4\lambda\sin^2(i\pi/2m)$. ¿Qué concluye sobre su estabilidad?

d) Compruebe con NumPy los valores propios de $A$ para $m=5$ con $\lambda=0.3125$ y $\lambda=0.625$.
""", BU + "ejercicios 13 y 14 del conjunto 12.2, p. 737 (respuesta del 13 en p. 857).",
r"""
a) Para una fila interior $j$:
\[
\lambda\sin\frac{i(j-1)\pi}{m}+(1-2\lambda)\sin\frac{ij\pi}{m}+\lambda\sin\frac{i(j+1)\pi}{m}=\left[1-2\lambda+2\lambda\cos\frac{i\pi}m\right]\sin\frac{ij\pi}m,
\]
usando $\sin(a-b)+\sin(a+b)=2\sin a\cos b$. Como $1-\cos\theta=2\sin^2(\theta/2)$, el corchete es $1-4\lambda\sin^2(i\pi/2m)=\mu_i$. Las filas primera y última también cumplen la igualdad porque $\sin(0)=0$ y $\sin(im\pi/m)=0$ hacen el papel de los extremos nulos.

b) El error se propaga como $\mathbf e^{(j)}=A^j\mathbf e^{(0)}$; como $A$ es simétrica, el método es estable si $|\mu_i|\le1$ para todo $i$. Siempre $\mu_i\le1$; la condición $\mu_i\ge-1$ exige $4\lambda\sin^2(i\pi/2m)\le2$, y como el seno puede acercarse a 1 (modo $i=m-1$) se pide $\lambda\le\frac12$.

c) $\mathbf w^{(j+1)}=B^{-1}\mathbf w^{(j)}$ y los valores propios de $B^{-1}$ son $1/\left(1+4\lambda\sin^2(i\pi/2m)\right)\in(0,1)$ para todo $\lambda>0$: el método implícito es incondicionalmente estable.

d)""" + tabla([("i", [1, 2, 3, 4]), (r"\mu_i\ (\lambda=0.3125)", list(mu_f(0.3125, 5))), (r"\mu_i\ (\lambda=0.625)", list(mu_f(0.625, 5)))], d=6) + r"""
\texttt{numpy.linalg.eigvals} da los mismos valores. Con $\lambda=0.625$, $\mu_4=""" + num(mu_f(0.625, 5)[3], 4) + r"""$: el modo más oscilante se amplifica, que es lo que se observa en el ejercicio 5a de Burden.
""")

# 17. Burden 12.2 ej. 6a, 8a y 10a: comparación de los tres métodos
f17 = lambda x: np.sin(np.pi / 4 * x) * (1 + 2 * np.cos(np.pi / 4 * x))
u17 = lambda x, t: np.exp(-t) * np.sin(np.pi / 2 * x) + np.exp(-t / 4) * np.sin(np.pi / 4 * x)
R17 = {m: burden(m, 4 / np.pi ** 2, 4, 20, f17, 0.04, 10) for m in ("explicito", "implicito", "cn")}
x17 = R17["cn"][0]; lam17 = R17["cn"][1]
err17 = {m: abs(R17[m][2][-1] - u17(x17, 0.4)).max() for m in R17}
assert err17["cn"] < err17["explicito"] < err17["implicito"]
sel17 = [4, 9, 14]
ej("Burden 12.2 ej. 6a, 8a y 10a",
r"""
Aproxime la solución de
\[
\frac{\partial u}{\partial t}-\frac4{\pi^2}\frac{\partial^2u}{\partial x^2}=0,\qquad 0<x<4,\ t>0;
\]
\[
u(0,t)=u(4,t)=0,\qquad u(x,0)=\sin\frac{\pi x}4\left(1+2\cos\frac{\pi x}4\right),
\]
con $h=0.2$ y $k=0.04$ hasta $t=0.4$, usando los métodos explícito, implícito simple y de Crank-Nicolson. La solución exacta es $u(x,t)=e^{-t}\sin\frac{\pi x}2+e^{-t/4}\sin\frac{\pi x}4$.

a) Calcule $\lambda$ y verifique la estabilidad del método explícito.

b) Compare los tres métodos con la solución exacta en $t=0.4$ y explique el orden de los errores.
""", BU + "ejercicios 6a, 8a y 10a del conjunto 12.2, p. 737.",
r"""
a) $\lambda=\alpha^2k/h^2=\dfrac{4}{\pi^2}\cdot\dfrac{0.04}{0.04}=""" + num(lam17, 6) + r"""\le\frac12$: el explícito es estable. Observe que $\sin\frac{\pi x}4\cdot2\cos\frac{\pi x}4=\sin\frac{\pi x}2$, así que el dato inicial es la suma de dos modos, cada uno de los cuales decae con su propia rapidez.

b) En $t=0.4$ (diez pasos):
""" + tabla([("x", [x17[i] for i in sel17]), (r"\text{explícito}", [R17["explicito"][2][-1][i] for i in sel17]), (r"\text{implícito}", [R17["implicito"][2][-1][i] for i in sel17]),
              (r"\text{CN}", [R17["cn"][2][-1][i] for i in sel17]), (r"u\ \text{exacta}", [u17(x17[i], 0.4) for i in sel17])], d=6) + r"""
Error máximo en los nodos: explícito """ + sig(err17["explicito"], 2) + r""", implícito """ + sig(err17["implicito"], 2) + r""", Crank-Nicolson """ + sig(err17["cn"], 2) + r""". Los dos primeros son de orden $O(k+h^2)$ y sus errores temporales tienen signos opuestos: el explícito amortigua los modos un poco más que la solución exacta y el implícito un poco menos, y en este caso el implícito queda más lejos. Crank-Nicolson, de orden $O(k^2+h^2)$, es el más exacto con el mismo costo por paso que el implícito.
""")

# ================================================================== CÓDIGO
os.makedirs(CARPETA, exist_ok=True)
def programa(nombre, texto):
    with open(f"{CARPETA}/{nombre}", "w") as f:
        f.write(texto.lstrip())
    return ejecutar(CARPETA, nombre)

# 18. Chapra 30.8 y 30.9: programa del método explícito
out18 = programa("U7-explicito.py", r'''
# Método explícito para la ecuación de calor en una barra
# (Chapra, problemas 30.8 y 30.9)
import numpy as np


def explicito(L, dx, dt, tf, k, T0, izq, der):
    """Resuelve dT/dt = k d2T/dx2 con el método explícito (ec. 30.5).
    T0: temperatura inicial (número o arreglo con los n+1 nodos).
    izq, der: ("D", T) temperatura fija o ("N", dT/dx) derivada fija.
    Devuelve x, la lista de tiempos y la lista de perfiles."""
    n = round(L / dx)
    lam = k * dt / dx**2
    if lam > 0.5:
        raise ValueError(f"lambda = {lam:.4f} > 1/2: el método es inestable")
    x = np.linspace(0, L, n + 1)
    T = np.full(n + 1, T0, dtype=float)
    if izq[0] == "D":
        T[0] = izq[1]
    if der[0] == "D":
        T[-1] = der[1]
    tiempos, perfiles = [0.0], [T.copy()]
    for paso in range(round(tf / dt)):
        Tn = T.copy()
        Tn[1:-1] = T[1:-1] + lam * (T[2:] - 2 * T[1:-1] + T[:-2])
        if izq[0] == "N":   # nodo imaginario T[-1] = T[1] - 2 dx (dT/dx)
            Tn[0] = T[0] + lam * (2 * T[1] - 2 * T[0] - 2 * dx * izq[1])
        if der[0] == "N":   # nodo imaginario T[n+1] = T[n-1] + 2 dx (dT/dx)
            Tn[-1] = T[-1] + lam * (2 * T[-2] - 2 * T[-1] + 2 * dx * der[1])
        T = Tn
        tiempos.append((paso + 1) * dt)
        perfiles.append(T.copy())
    return x, tiempos, perfiles


k = 0.835                      # aluminio, cm^2/s
print("Ejemplo 30.1: T(0) = 100, T(10) = 50, inicial 0, dt = 0.1")
x, t, P = explicito(10, 2, 0.1, 0.2, k, 0.0, ("D", 100), ("D", 50))
for j in (1, 2):
    print(f"t = {t[j]:.1f} s:", np.round(P[j][1:-1], 6))

print("\nProblema 30.2: dT/dx(0) = 1, dT/dx(10) = 0, inicial 50")
x, t, P = explicito(10, 2, 0.1, 30, k, 50.0, ("N", 1), ("N", 0))
print("   t      T(0)     T(4)     T(10)   media")
for j in (0, 100, 200, 300):
    media = np.trapezoid(P[j], x) / 10
    print(f"{t[j]:5.1f} {P[j][0]:8.4f} {P[j][2]:8.4f} {P[j][-1]:8.4f}"
          f" {media:8.4f}")

try:
    explicito(10, 2, 3.0, 30, k, 0.0, ("D", 100), ("D", 50))
except ValueError as e:
    print("\nCon dt = 3 s:", e)
''')
assert "4.087847 0.043577 0.021788 2.043923" in out18
assert "49.1650" in out18 and "47.4950" in out18
ej("Chapra 30.8 y 30.9",
r"""
Escriba en Python una función para el método explícito de la ecuación de calor en una barra,
""" + EXPL + r"""
que reciba la longitud, $\Delta x$, $\Delta t$, el tiempo final, $k$, la temperatura inicial y, para cada extremo, una condición de Dirichlet (temperatura fija) o de derivada fija (con un nodo imaginario). La función debe rechazar un $\lambda>\frac12$.

a) Pruébela con el ejemplo 30.1 de Chapra y Canale: barra de aluminio de 10 cm, $k=0.835$ cm$^2$/s, $\Delta x=2$ cm, $\Delta t=0.1$ s, inicialmente a 0~°C, $T(0)=100$~°C y $T(10)=50$~°C. El libro obtiene, en $t=0.2$ s, $T=(4.0878,\ 0.043577,\ 0.021788,\ 2.0439)$.

b) Úsela para el problema 30.2: la barra está inicialmente a 50~°C, $\partial T/\partial x=1$ en $x=0$ y $\partial T/\partial x=0$ en $x=10$. Reporte la temperatura de los extremos y la media hasta $t=30$ s.
""", CH + "problemas 30.8 y 30.9, p. 690 (ejemplo 30.1, p. 680, y problema 30.2, p. 689).",
codigo("U7-explicito.py") + salida("U7-explicito.py") + r"""
a) Se reproduce el ejemplo 30.1. Las operaciones con rebanadas, \texttt{T[2:] - 2*T[1:-1] + T[:-2]}, calculan la segunda diferencia de todos los nodos interiores a la vez. Las temperaturas de Dirichlet quedan fijas porque los nodos extremos solo se actualizan cuando la condición es de derivada.

b) La media baja 0.835~°C cada 10 s, es decir, 0.0835~°C/s $=k\,(\partial T/\partial x)/L$: el calor sale por el extremo izquierdo a ritmo constante y no hay estado estacionario. Con $\Delta t=3$ s la función se niega a calcular, porque $\lambda=0.626>\frac12$.
""")

# 19. Chapra 30.10 y 30.11: implícito y Crank-Nicolson con Thomas
out19 = programa("U7-implicito-cn.py", r'''
# Métodos implícito simple y de Crank-Nicolson para la ecuación de calor
# (Chapra, problemas 30.10 y 30.11)
import numpy as np


def thomas(e, f, g, r):
    """Sistema tridiagonal: e subdiagonal, f diagonal, g superdiagonal."""
    n = len(f)
    f = np.array(f, float); r = np.array(r, float); e = np.array(e, float)
    for i in range(1, n):                 # descomposición y sustitución
        e[i] = e[i] / f[i - 1]
        f[i] = f[i] - e[i] * g[i - 1]
        r[i] = r[i] - e[i] * r[i - 1]
    x = np.zeros(n)
    x[-1] = r[-1] / f[-1]
    for i in range(n - 2, -1, -1):        # sustitución hacia atrás
        x[i] = (r[i] - g[i] * x[i + 1]) / f[i]
    return x


def calor(metodo, L, dx, dt, pasos, k, T0, Ta, Tb):
    """metodo: "implicito" (ecs. 30.8-30.11) o "cn" (ecs. 30.14-30.16).
    Extremos fijos T(0) = Ta y T(L) = Tb. Devuelve los perfiles interiores."""
    n = round(L / dx) - 1                 # nodos interiores
    lam = k * dt / dx**2
    T = np.full(n, T0, dtype=float)
    if metodo == "implicito":
        d, o = 1 + 2 * lam, -lam
    else:
        d, o = 2 * (1 + lam), -lam
    e = np.full(n, o); g = np.full(n, o); f = np.full(n, d)
    perfiles = [T.copy()]
    for _ in range(pasos):
        if metodo == "implicito":
            r = T.copy()
            r[0] += lam * Ta; r[-1] += lam * Tb
        else:
            Tc = np.concatenate(([Ta], T, [Tb]))
            r = lam * Tc[:-2] + 2 * (1 - lam) * Tc[1:-1] + lam * Tc[2:]
            r[0] += lam * Ta; r[-1] += lam * Tb
        T = thomas(e, f, g, r)
        perfiles.append(T.copy())
    return perfiles


for met, nombre in [("implicito", "Implícito (ejemplo 30.2)"),
                    ("cn", "Crank-Nicolson (ejemplo 30.3)")]:
    P = calor(met, 10, 2, 0.1, 2, 0.835, 0.0, 100, 50)
    print(nombre)
    for j in (1, 2):
        print(f"  t = {0.1 * j:.1f} s:", np.round(P[j], 4))
P = calor("cn", 10, 2, 0.1, 100, 0.835, 0.0, 100, 50)
print(f"Crank-Nicolson, T(2, 10) = {P[-1][0]:.4f}  (analítico 64.8018)")
''')
for v in ["2.0047", "0.0406", "1.0023", "2.045", "1.0225", "4.0073", "0.0826", "0.0422", "2.0036", "64.7305"]:
    assert v in out19, v
ej("Chapra 30.10 y 30.11",
r"""
Escriba en Python una función que resuelva la ecuación de calor en una barra con extremos a temperatura fija mediante el método implícito simple,
""" + IMPL + r"""
o el de Crank-Nicolson,
""" + CN + r"""
resolviendo en cada paso el sistema tridiagonal con el algoritmo de Thomas.

a) Pruébela con los ejemplos 30.2 y 30.3 de Chapra y Canale (barra de aluminio de 10 cm, $k=0.835$ cm$^2$/s, $\Delta x=2$ cm, $\Delta t=0.1$ s, inicialmente a 0~°C, $T(0)=100$~°C, $T(10)=50$~°C). El libro obtiene:
\[
\begin{array}{ll}
\text{implícito, } t=0.1\text{ s:} & (2.0047,\ 0.0406,\ 0.0209,\ 1.0023)\\
\text{Crank-Nicolson, } t=0.1\text{ s:} & (2.0450,\ 0.0210,\ 0.0107,\ 1.0225)\\
\text{Crank-Nicolson, } t=0.2\text{ s:} & (4.0073,\ 0.0826,\ 0.0422,\ 2.0036)
\end{array}
\]

b) ¿Cuántas operaciones requiere cada paso? Compárelo con resolver el sistema por eliminación de Gauss.
""", CH + "problemas 30.10 y 30.11, p. 690 (ejemplos 30.2 y 30.3, pp. 683--685).",
codigo("U7-implicito-cn.py") + salida("U7-implicito-cn.py") + r"""
a) Se reproducen los ejemplos 30.2 y 30.3. En Crank-Nicolson el lado derecho usa los valores del paso anterior, incluidos los extremos, y a la primera y última ecuación se les suma además $\lambda T_a$ y $\lambda T_b$ del nuevo nivel de tiempo. (En la matriz impresa del ejemplo 30.3 aparece $-0.20875$ en la segunda fila; el valor correcto es $-0.020875$.)

b) El algoritmo de Thomas hace del orden de $8n$ operaciones por paso (descomposición, sustitución hacia adelante y hacia atrás), frente a unas $2n^3/3$ de la eliminación de Gauss sobre la matriz llena. Como la matriz no cambia entre pasos, podría incluso guardarse la descomposición y repetir solo las sustituciones. Por eso los métodos implícitos, aunque resuelven un sistema en cada paso, cuestan casi lo mismo por paso que el explícito y permiten pasos de tiempo mucho mayores.
""")

# 20. Chapra 30.5: Crank-Nicolson con Δx = 1 cm
out20 = programa("U7-cn-dx1.py", r'''
# Crank-Nicolson con dx = 1 cm (Chapra, problema 30.5)
import numpy as np


def crank_nicolson(L, dx, dt, tf, k, Ta, Tb):
    n = round(L / dx) - 1
    lam = k * dt / dx**2
    B = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)   # tridiag(-1, 2, -1)
    A = 2 * np.eye(n) + lam * B               # lado izquierdo
    C = 2 * np.eye(n) - lam * B               # lado derecho
    b = np.zeros(n); b[0], b[-1] = Ta, Tb
    T = np.zeros(n)
    res = {}
    for paso in range(1, round(tf / dt) + 1):
        T = np.linalg.solve(A, C @ T + 2 * lam * b)
        res[round(paso * dt, 10)] = T.copy()
    return np.linspace(dx, L - dx, n), res


def analitica(x, t, L=10, k=0.835, Ta=100, Tb=50, nt=100):
    """Ec. 30.17 aplicada dos veces (superposición)."""
    s = Ta * (1 - x / L) + Tb * x / L
    for m in range(1, nt + 1):
        e = np.exp(-(m * np.pi) ** 2 * k * t / L**2)
        s += 2 / (m * np.pi) * (-1) ** m * e * (
            Tb * np.sin(m * np.pi * x / L) + Ta * np.sin(m * np.pi * (L - x) / L))
    return s


for dx in (2, 1):
    x, R = crank_nicolson(10, dx, 0.1, 10, 0.835, 100, 50)
    i = round(2 / dx) - 1                       # nodo x = 2 cm
    print(f"dx = {dx} cm: T(2, 0.1) = {R[0.1][i]:.4f}   "
          f"T(2, 0.2) = {R[0.2][i]:.4f}   T(2, 10) = {R[10.0][i]:.4f}")
print(f"Analítica:  T(2, 10) = {analitica(2, 10):.4f}")
x, R = crank_nicolson(10, 1, 0.1, 10, 0.835, 100, 50)
print("\nt = 10 s, dx = 1 cm")
print("  x    numérica   analítica")
for xi, Ti in zip(x, R[10.0]):
    print(f"{xi:4.0f} {Ti:10.4f} {analitica(xi, 10):10.4f}")
''')
m20 = re.search(r"dx = 1 cm: T\(2, 0.1\) = ([\d.]+)\s+T\(2, 0.2\) = ([\d.]+)\s+T\(2, 10\) = ([\d.]+)", out20)
T20 = float(m20.group(3))
T20g = float(re.search(r"dx = 2 cm: .*T\(2, 10\) = ([\d.]+)", out20).group(1))
assert abs(T20 - 64.8018) < abs(T20g - 64.8018) / 3
ej("Chapra 30.5",
r"""
Repita el ejemplo 30.3 de Chapra y Canale (Crank-Nicolson para la barra de aluminio de 10 cm, $k=0.835$ cm$^2$/s, $\Delta t=0.1$ s, inicialmente a 0~°C, $T(0)=100$~°C y $T(10)=50$~°C), pero con $\Delta x=1$ cm. Escriba un programa que:

a) calcule las temperaturas en $t=0.1$ s, $0.2$ s y $10$ s con $\Delta x=2$ cm y con $\Delta x=1$ cm;

b) compare $T(2,\,10)$ con la solución analítica (ecuación 30.17 por superposición), $T(2,\,10)=64.8018$, y explique el efecto de reducir $\Delta x$.
""", CH + "problema 30.5, p. 690 (ejemplos 30.3 y 30.4, pp. 685--686).",
codigo("U7-cn-dx1.py") + salida("U7-cn-dx1.py") + r"""
Con $\Delta x=1$ cm hay 9 nodos interiores y $\lambda=0.835(0.1)/1=0.0835$, cuatro veces mayor que con $\Delta x=2$ cm (Crank-Nicolson sigue siendo estable). En $t=0.1$ s la temperatura en $x=2$ cm es mucho menor que con $\Delta x=2$ cm: ese nodo ya no es vecino del extremo caliente, y el calor tiene que atravesar el nodo $x=1$ cm.

En $t=10$ s, $T(2,\,10)$ pasa de """ + num(T20g, 4) + r""" ($\Delta x=2$ cm) a """ + num(T20, 4) + r""" ($\Delta x=1$ cm), frente a 64.8018 exacto: el error baja de """ + num(64.8018 - T20g, 4) + r""" a """ + num(abs(64.8018 - T20), 4) + r""", a menos de la cuarta parte, coherente con un error espacial $O(\Delta x^2)$. Esto confirma lo que dice el ejemplo 30.4: con $\Delta x$ fijo los métodos tienden a 64.73, y para acercarse al valor analítico hay que refinar también la malla en $x$.
""")

# 21. Chapra 30.13: forma adimensional, Δt creciente
out21 = programa("U7-adimensional.py", r'''
# Ecuación de calor adimensional con Crank-Nicolson y paso de tiempo
# creciente (Chapra, problema 30.13)
#   u_t = u_xx, 0 < x < 1;  u(0, t) = 0, u(1, t) = 1;  u(x, 0) = 0
import numpy as np


def serie(x, t, nt=200):
    """Solución exacta (ec. 30.17 con L = 1, k = 1 y T = 1)."""
    s = x.copy()
    for n in range(1, nt + 1):
        s += (2 / (n * np.pi) * (-1) ** n * np.sin(n * np.pi * x)
              * np.exp(-(n * np.pi) ** 2 * t))
    return s


def crank_nicolson(dx, dt0, factor, tf):
    n = round(1 / dx) - 1
    x = np.linspace(dx, 1 - dx, n)
    B = 2 * np.eye(n) - np.eye(n, k=1) - np.eye(n, k=-1)
    b = np.zeros(n); b[-1] = 1.0             # u(1) = 1
    u = np.zeros(n); t = 0.0; dt = dt0
    historia = [(t, dt, u.copy())]
    while t < tf - 1e-12:
        dt = min(dt, tf - t)
        lam = dt / dx**2
        u = np.linalg.solve(2 * np.eye(n) + lam * B,
                            (2 * np.eye(n) - lam * B) @ u + 2 * lam * b)
        t += dt
        historia.append((t, dt, u.copy()))
        dt *= factor                          # aumenta dt un 10 %
    return x, historia


x, H = crank_nicolson(0.05, 1e-3, 1.1, 1.0)
print(f"{len(H) - 1} pasos hasta t = 1 (dt final = {H[-1][1]:.4f})")
print("   t        dt     u(0.5)   exacta   error máx.")
for t, dt, u in H[::6] + [H[-1]]:
    ue = serie(x, t) if t > 0 else np.zeros_like(x)
    e = np.abs(u - ue).max()
    print(f"{t:7.4f} {dt:8.5f} {u[9]:8.5f} {ue[9]:8.5f} {e:9.2e}")

x, H2 = crank_nicolson(0.05, 1e-3, 1.0, 1.0)
print(f"\nCon dt fijo = 0.001: {len(H2) - 1} pasos,"
      f" error máx. en t = 1: {np.abs(H2[-1][2] - serie(x, 1.0)).max():.2e}")
''')
n21 = int(re.search(r"(\d+) pasos hasta", out21).group(1))
e21v = re.search(r"1\.0000 +[\d.]+ +[\d.]+ +[\d.]+ +([\d.e+-]+)", out21).group(1)
e21f = re.search(r"en t = 1: ([\d.e+-]+)", out21).group(1)
ej("Chapra 30.13",
r"""
La forma adimensional de la conducción de calor en una barra aislada es $\dfrac{\partial u}{\partial \bar t}=\dfrac{\partial^2u}{\partial\bar x^2}$, con $\bar x=x/L$, $\bar t=t/(\rho CL^2/k)$ y $u=(T-T_0)/(T_L-T_0)$, donde $T_0$ y $T_L$ son las temperaturas de los extremos. Las condiciones son $u(0,\bar t)=0$, $u(1,\bar t)=1$ y $u(\bar x,0)=0$ para $0<\bar x<1$.

a) Escriba un programa que la resuelva con Crank-Nicolson, $\Delta\bar x=0.05$, $\Delta\bar t$ inicial de $0.001$ y aumentando $\Delta\bar t$ un 10~\% en cada paso, hasta $\bar t=1$.

b) Compare $u(0.5,\bar t)$ con la solución exacta (ecuación 30.17 con $L=1$, $k=1$ y $\bar T=1$) y tabule el error máximo a lo largo del tiempo (en lugar de la gráfica que pide el libro).

c) ¿Qué ventaja tiene aumentar el paso? ¿Por qué no sería posible con el método explícito?
""", CH + "problema 30.13, p. 690 (ecuación 30.17, p. 685).",
codigo("U7-adimensional.py") + salida("U7-adimensional.py") + r"""
a) Como $\Delta\bar t$ cambia en cada paso, $\lambda=\Delta\bar t/\Delta\bar x^2$ también cambia y la matriz se arma de nuevo en cada paso. El último paso se recorta para terminar exactamente en $\bar t=1$.

b) La solución se acerca al estado estacionario $u=\bar x$ ($u(0.5)=0.5$). El error es mayor al comienzo, cuando el cambio brusco entre $u=0$ y el extremo $u=1$ está mal resuelto por la malla, y luego disminuye a medida que la solución se suaviza.

c) Se llega a $\bar t=1$ en """ + str(n21) + r""" pasos en lugar de 1000. El error final, $""" + sig(float(e21v), 3) + r"""$, es mayor que con el paso fijo de 0.001 ($""" + sig(float(e21f), 3) + r"""$), pero de sobra suficiente: el paso es pequeño cuando la solución cambia rápido y grande cuando ya casi no cambia. Al final $\lambda$ llega a varias decenas; el método explícito exige $\lambda\le\frac12$, es decir, $\Delta\bar t\le0.00125$ durante toda la simulación, y no podría aumentar el paso.
""")

# 22. Burden 12.2 ej. 5b, 7b y 9b: los tres métodos
out22 = programa("U7-tres-metodos.py", r'''
# Explícito, implícito y Crank-Nicolson para u_t = u_xx en (0, pi)
# u(0, t) = u(pi, t) = 0, u(x, 0) = sin x   (Burden, ejercicios 5b, 7b y 9b)
import numpy as np


def calor(metodo, m, k, N, f, l):
    """Método 'explicito', 'implicito' o 'cn' con m subintervalos,
    paso k y N pasos. Extremos en cero."""
    h = l / m
    lam = k / h**2
    x = h * np.arange(1, m)
    B = 2 * np.eye(m - 1) - np.eye(m - 1, k=1) - np.eye(m - 1, k=-1)
    I = np.eye(m - 1)
    w = f(x)
    for _ in range(N):
        if metodo == "explicito":
            w = (I - lam * B) @ w
        elif metodo == "implicito":
            w = np.linalg.solve(I + lam * B, w)
        else:
            w = np.linalg.solve(I + lam / 2 * B, (I - lam / 2 * B) @ w)
    return x, w, lam


exacta = lambda x, t: np.exp(-t) * np.sin(x)
for met in ("explicito", "implicito", "cn"):
    x, w, lam = calor(met, 10, 0.05, 10, np.sin, np.pi)
    print(f"{met:10s} lambda = {lam:.4f}")
    for i in (2, 5, 8):
        print(f"   x = {x[i]:.8f}  w = {w[i]:.7f}"
              f"  u = {exacta(x[i], 0.5):.7f}"
              f"  error = {abs(w[i] - exacta(x[i], 0.5)):.2e}")

print("\nExplícito con más pasos (k = 0.05):")
for N in (10, 100, 200, 300):
    x, w, lam = calor("explicito", 10, 0.05, N, np.sin, np.pi)
    print(f"  t = {N * 0.05:5.1f}: max|w| = {np.abs(w).max():.3e}"
          f"   max|u| = {np.exp(-N * 0.05):.3e}")
''')
for v in ["0.4864823", "0.5718943", "0.1858197", "0.4986092", "0.5861503", "0.1904518", "0.4926589", "0.5791553", "0.1881790"]:
    assert v in out22, v
ej("Burden 12.2 ej. 5b, 7b y 9b",
r"""
Escriba un programa que aproxime la solución de
\[
\frac{\partial u}{\partial t}-\frac{\partial^2u}{\partial x^2}=0,\qquad 0<x<\pi,\ t>0;\qquad u(0,t)=u(\pi,t)=0,\qquad u(x,0)=\sin x,
\]
con $h=\pi/10$ y $k=0.05$, por los métodos explícito, implícito simple y de Crank-Nicolson.

a) Compare los tres en $t=0.5$, en $x=3\pi/10$, $6\pi/10$ y $9\pi/10$, con la solución exacta $u(x,t)=e^{-t}\sin x$.

b) Calcule $\lambda$. ¿Es estable el método explícito? Avance más pasos y explique lo que observa.
""", BU + "ejercicios 5b, 7b y 9b del conjunto 12.2, pp. 736--737 (respuestas en pp. 855--856).",
codigo("U7-tres-metodos.py") + salida("U7-tres-metodos.py") + r"""
a) Los resultados coinciden con las respuestas del libro (por ejemplo, en $x=3\pi/10$: 0.4986092 con el implícito y 0.4926589 con Crank-Nicolson). La única diferencia es el explícito en $x=3\pi/10$: el libro da 0.4864832 y el programa 0.4864823, al parecer dos cifras transpuestas en la respuesta del libro, pues los otros dos valores coinciden en todas las cifras. El explícito queda por debajo de la solución exacta, el implícito por encima y Crank-Nicolson es el más cercano, con un error unas diez veces menor.

b) $\lambda=0.05/(\pi/10)^2=0.5066>\frac12$, así que no se cumple la condición $\lambda\le\frac12$. Sin embargo, esa condición es suficiente para cualquier $m$; la condición exacta para esta malla es que todos los factores $\mu_i=1-4\lambda\sin^2(i\pi/2m)$ cumplan $|\mu_i|\le1$. El modo más oscilante, $i=9$, tiene $\mu_9=1-4(0.5066)\sin^2(9\pi/20)=""" + num(1 - 4 * 0.05 / (np.pi / 10) ** 2 * np.sin(9 * np.pi / 20) ** 2, 4) + r"""$, de valor absoluto menor que 1: con $m=10$ el método es estable si $\lambda\le\dfrac1{2\sin^2(9\pi/20)}=""" + num(1 / (2 * np.sin(9 * np.pi / 20) ** 2), 4) + r"""$. Por eso, al avanzar hasta $t=15$, $\max|w|$ sigue decayendo como $e^{-t}$. Con una malla más fina ($m$ mayor) el límite se acerca a $\frac12$ y $\lambda=0.5066$ sí sería inestable.
""")

# ================================================================== APLICACIÓN
# 23. Chapra 30.16: extremo con convección (condición de Robin)
k23, kp23, hc23, Ta23, dx23 = 2e-5, 10.0, 25.0, 50.0, 0.01
beta23 = hc23 / kp23
nod23, L23, g23 = operador(99, ("R", beta23, Ta23), ("N", 0.0), dx23)
def robin(dt, tf):
    lam = k23 * dt / dx23 ** 2
    R = parabolica("cn", np.zeros(101), lam, dt, round(tf / dt), L23, g23)
    return R
tiempos23 = [1, 6, 24, 72]
R23 = robin(60.0, 72 * 3600); R23f = robin(10.0, 72 * 3600)
sel23 = [0, 10, 25, 50, 100]
T23 = {h: R23[round(h * 60)] for h in tiempos23}
dif23 = max(abs(R23[round(h * 60)] - R23f[round(h * 360)]).max() for h in tiempos23)
assert dif23 < 0.05 and T23[72].min() > 45 and T23[72].max() < 50
dtmax23 = dx23 ** 2 / (k23 * (2 + 2 * dx23 * beta23))
ej("Chapra 30.16",
r"""
Una barra horizontal de 1 m, aislada lateralmente y con el extremo derecho aislado, está inicialmente a 0~°C. Su extremo izquierdo ($x=0$) intercambia calor por convección con el aire a $T_a=50$~°C:
\[
-k'\frac{\partial T}{\partial x}\bigg|_{x=0}=h\,(T_a-T_0),
\]
con $k'=10$ W/(m$\cdot$°C) (conductividad), $h=25$ W/(m$^2\cdot$°C) (coeficiente de convección) y $T_0$ la temperatura de la barra en $x=0$. La temperatura cumple $\partial T/\partial t=k\,\partial^2T/\partial x^2$ con $k=2\times10^{-5}$ m$^2$/s.

a) Con $\Delta x=1$ cm, deduzca la ecuación del nodo $x=0$ usando un nodo imaginario.

b) ¿Qué $\Delta t$ máximo permitiría el método explícito?

c) Con Crank-Nicolson y $\Delta t=60$ s, calcule la temperatura en $x=0$, 10, 25, 50 y 100 cm después de 1, 6, 24 y 72 horas. (El libro no fija el tiempo final; se eligen estos instantes.) Verifique el resultado con $\Delta t=10$ s.

d) Interprete el resultado.
""", CH + "problema 30.16, p. 690.",
r"""
a) La diferencia centrada da $\dfrac{T_1-T_{-1}}{2\Delta x}=-\dfrac{h}{k'}(T_a-T_0)$, de donde $T_{-1}=T_1+2\Delta x\,\beta\,(T_a-T_0)$ con $\beta=h/k'=""" + num(beta23, 1) + r"""$ m$^{-1}$. En la ecuación del nodo 0:
\[
\frac{dT_0}{dt}=\frac{k}{\Delta x^2}\left[2T_1-(2+2\Delta x\beta)\,T_0+2\Delta x\beta\,T_a\right]=\frac{k}{\Delta x^2}\left[2T_1-""" + num(2 + 2 * dx23 * beta23, 2) + r"""\,T_0+""" + num(2 * dx23 * beta23 * Ta23, 1) + r"""\right].
\]
En $x=1$ m (aislado), $T_{101}=T_{99}$. Hay 101 incógnitas.

b) El coeficiente de $T_0$ en la fórmula explícita es $1-\lambda(2+2\Delta x\beta)$, que no debe ser negativo: $\Delta t\le\dfrac{\Delta x^2}{k(2+2\Delta x\beta)}=""" + num(dtmax23, 3) + r"""$ s, algo menor que el límite $\Delta x^2/(2k)=2.5$ s de los nodos interiores. Para simular días harían falta cientos de miles de pasos; con Crank-Nicolson y $\Delta t=60$ s ($\lambda=""" + num(k23 * 60 / dx23 ** 2, 0) + r"""$) basta con unos miles.

c) Temperaturas (°C):
""" + tabla([("t\\ (\\text{h})", tiempos23)] + [(f"x={sel23[c]}\\ \\text{{cm}}", [T23[h][sel23[c]] for h in tiempos23]) for c in range(5)], d=2) + r"""
Con $\Delta t=10$ s los valores cambian menos de """ + num(max(dif23, 0.01), 2) + r"""~°C.

d) La barra se calienta desde el extremo convectivo. El extremo $x=0$ no salta a 50~°C, como ocurriría con una temperatura fija: el aire entrega calor a razón $h(T_a-T_0)$, que disminuye a medida que $T_0$ se acerca a $T_a$. El calor avanza por difusión con una escala de tiempo $L^2/k=5\times10^4$ s, unas 14 horas, y como el extremo derecho está aislado la barra entera tiende a 50~°C; a las 72 horas ya está entre """ + num(T23[72].min(), 1) + " y " + num(T23[72].max(), 1) + r"""~°C.
""")

# 24. Chapra 30.7: advección-difusión con reacción, esquema explícito
D24, U24, k24, dx24, dt24 = 100.0, 1.0, 0.15, 1.0, 0.005
n24 = 10
def paso24(c, dt24=dt24):
    cg = np.concatenate((c, [c[-2]]))                   # c[11] = c[9]
    cn = c.copy()
    cn[1:] = c[1:] + dt24 * (D24 * (cg[2:] - 2 * c[1:] + c[:-1]) / dx24 ** 2
                             - U24 * (cg[2:] - c[:-1]) / (2 * dx24) - k24 * c[1:])
    return cn
c24 = np.zeros(n24 + 1); c24[0] = 100
hist24 = {}
for p in range(1, 20001):
    c24 = paso24(c24)
    if p in (100, 200, 400, 20000):
        hist24[p * dt24] = c24.copy()
def radio24(dt):
    J = np.zeros((n24, n24))
    for q in range(n24):
        e = np.zeros(n24 + 1); e[q + 1] = 1; J[:, q] = paso24(e, dt)[1:]
    return max(abs(np.linalg.eigvals(J)))
rho24 = radio24(dt24); rho24b = radio24(0.00505)
assert rho24b > 1
A24 = np.zeros((n24, n24)); b24 = np.zeros(n24)
for a in range(n24):
    i = a + 1
    A24[a, a] = -2 * D24 / dx24 ** 2 - k24
    if i == n24:
        A24[a, a - 1] = 2 * D24 / dx24 ** 2
    else:
        if a > 0: A24[a, a - 1] = D24 / dx24 ** 2 + U24 / (2 * dx24)
        else: b24[a] -= (D24 / dx24 ** 2 + U24 / (2 * dx24)) * 100
        A24[a, a + 1] = D24 / dx24 ** 2 - U24 / (2 * dx24)
est24 = np.linalg.solve(A24, b24)
r1, r2 = [(U24 + s * np.sqrt(U24 ** 2 + 4 * k24 * D24)) / (2 * D24) for s in (1, -1)]
M = np.array([[1, 1], [r1 * np.exp(10 * r1), r2 * np.exp(10 * r2)]]); C1, C2 = np.linalg.solve(M, [100, 0])
an24 = lambda x: C1 * np.exp(r1 * x) + C2 * np.exp(r2 * x)
x24 = np.arange(n24 + 1.0)
assert rho24 < 1 and np.allclose(hist24[100.0][1:], est24, atol=1e-8)
dtlim24 = dx24 ** 2 / (2 * D24 + k24 * dx24 ** 2)
ej("Chapra 30.7",
r"""
La ecuación de advección-difusión con reacción describe la concentración $c$ (mg/m$^3$) a lo largo de un reactor rectangular:
\[
\frac{\partial c}{\partial t}=D\frac{\partial^2c}{\partial x^2}-U\frac{\partial c}{\partial x}-kc,
\]
con $t$ en minutos, $D$ el coeficiente de difusión (m$^2$/min), $U$ la velocidad (m/min) y $k$ la tasa de reacción (min$^{-1}$).

a) Desarrolle un esquema explícito (diferencias centradas en $x$, hacia adelante en $t$).

b) Aplíquelo a un tanque de 10 m con $k=0.15$, $D=100$, $U=1$, $\Delta x=1$ m y $\Delta t=0.005$ min, concentración de entrada 100 y concentración inicial 0, de $t=0$ a $t=100$ min. Suponga $c(0,t)=100$ en la entrada y $\partial c/\partial x=0$ en la salida (el libro no precisa las condiciones de frontera). Reporte el perfil final.

c) Revise la estabilidad: el criterio $\Delta t\le\dfrac{(\Delta x)^2}{2D+k(\Delta x)^2}$ de la sección 32.1 de Chapra y Canale, ¿se cumple?

d) Compare el perfil final con la solución analítica del estado estacionario.
""", CH + "problema 30.7, p. 690 (sección 32.1, pp. 711--714).",
r"""
a)
\[
c_i^{l+1}=c_i^l+\Delta t\left[D\,\frac{c_{i+1}^l-2c_i^l+c_{i-1}^l}{\Delta x^2}-U\,\frac{c_{i+1}^l-c_{i-1}^l}{2\Delta x}-kc_i^l\right],
\]
con $c_0=100$ fijo y, en la salida, el nodo imaginario $c_{11}=c_9$.

b) Perfil (mg/m$^3$):
""" + tabla([("x", [str(int(v)) for v in x24]), (r"t=0.5", list(hist24[0.5])), (r"t=1", list(hist24[1.0])), (r"t=100", list(hist24[100.0])), (r"\text{analítica}", list(an24(x24)))], d=2) + r"""
Con $D=100$ m$^2$/min la mezcla es muy rápida ($L^2/D=1$ min): en un par de minutos se alcanza el estado estacionario, que se mantiene hasta $t=100$.

c) $\dfrac{(\Delta x)^2}{2D+k(\Delta x)^2}=\dfrac1{200.15}=""" + num(dtlim24, 7) + r"""$ min, de modo que $\Delta t=0.005$ lo excede por muy poco. Aun así la simulación no se vuelve inestable: el radio espectral de la matriz de iteración, con estas condiciones de frontera, es """ + num(rho24, 5) + r""" $<1$. El criterio del libro es una condición suficiente (garantiza coeficientes no negativos); la advección ($U\Delta x/(2D)=0.005$) apenas modifica el límite real. Pero el margen es mínimo: con $\Delta t=0.00505$ el radio espectral ya es """ + num(rho24b, 4) + r""" y la solución diverge.

d) En estado estacionario $Dc''-Uc'-kc=0$, con raíces $r=\dfrac{U\pm\sqrt{U^2+4kD}}{2D}$ ($r_1=""" + num(r1, 5) + r"""$, $r_2=""" + num(r2, 5) + r"""$), $c(0)=100$ y $c'(10)=0$. La simulación coincide con esa solución a menos de """ + num(abs(hist24[100.0] - an24(x24)).max(), 2) + r""" mg/m$^3$; la diferencia es el error de la discretización en $x$. La concentración baja solo hasta """ + num(hist24[100.0][-1], 1) + r""" en la salida porque la dispersión es tan fuerte que el tanque está casi completamente mezclado.
""")

# 25. Chapra 32.1: reactor con Δx = 1.25
def reactor(dx, D=2.0, U=1.0, k=0.2, cen=100.0, L=10.0):
    n = round(L / dx); a = D / (U * dx); b = k * dx / U
    A = np.zeros((n + 1, n + 1)); r = np.zeros(n + 1)
    A[0, 0] = 2 * a + b + 2 + dx * U / D; A[0, 1] = -2 * a; r[0] = (2 + dx * U / D) * cen
    for i in range(1, n):
        A[i, i - 1] = -(a + 0.5); A[i, i] = 2 * a + b; A[i, i + 1] = -(a - 0.5)
    A[n, n - 1] = -2 * a; A[n, n] = 2 * a + b
    return A, r, np.linalg.solve(A, r)
A25b, r25b, c25b = reactor(2.5)
assert np.allclose(np.round(c25b, 2), [76.44, 52.47, 36.06, 25.05, 19.09])
A25, r25, c25 = reactor(1.25)
def transitorio(dx, dt, tf, D=2.0, U=1.0, k=0.2, cen=100.0, L=10.0):
    n = round(L / dx); c = np.zeros(n + 1); out = {}
    for p in range(1, round(tf / dt) + 1):
        g = np.concatenate(([c[1] + 2 * dx * U / D * (cen - c[0])], c, [c[n - 1]]))
        c = c + dt * (D * (g[2:] - 2 * c + g[:-2]) / dx ** 2 - U * (g[2:] - g[:-2]) / (2 * dx) - k * c)
        out[round(p * dt, 10)] = c.copy()
    return out
dtl25 = 1.25 ** 2 / (2 * 2 + 0.2 * 1.25 ** 2)
tr25 = transitorio(1.25, 0.1, 40)
assert np.allclose(tr25[40.0], c25, atol=1e-6)
x25 = 1.25 * np.arange(9)
ej("Chapra 32.1",
r"""
En la sección 32.1 de Chapra y Canale se estudia un reactor alargado en el que una sustancia entra con concentración $c_{en}$, se dispersa, es arrastrada por el flujo y decae con cinética de primer orden:
\[
\frac{\partial c}{\partial t}=D\frac{\partial^2c}{\partial x^2}-U\frac{\partial c}{\partial x}-kc,\qquad
Uc_{en}=Uc_0-D\frac{\partial c_0}{\partial x}\ \text{(entrada)},\qquad \frac{\partial c}{\partial x}(L)=0\ \text{(salida)},
\]
con $D=2$, $U=1$, $k=0.2$, $c_{en}=100$ y $L=10$. Con diferencias centradas y nodos imaginarios en los extremos, el estado estacionario da un sistema tridiagonal con
\[
\text{entrada: }\left(\frac{2D}{U\Delta x}+\frac{k\Delta x}{U}+2+\frac{\Delta xU}{D}\right)c_0-\frac{2D}{U\Delta x}c_1=\left(2+\frac{\Delta xU}D\right)c_{en},
\]
\[
\text{interior: }-\left(\frac{D}{U\Delta x}+\frac12\right)c_{i-1}+\left(\frac{2D}{U\Delta x}+\frac{k\Delta x}{U}\right)c_i-\left(\frac{D}{U\Delta x}-\frac12\right)c_{i+1}=0,
\]
\[
\text{salida: }-\frac{2D}{U\Delta x}c_{n-1}+\left(\frac{2D}{U\Delta x}+\frac{k\Delta x}{U}\right)c_n=0 .
\]
a) Verifique que con $\Delta x=2.5$ se obtiene $c=(76.44,\ 52.47,\ 36.06,\ 25.05,\ 19.09)$, como en el libro.

b) Repita el cálculo con $\Delta x=1.25$ y compare.

c) Simule el transitorio (reactor inicialmente sin la sustancia) con el método explícito y $\Delta x=1.25$. ¿Qué $\Delta t$ es estable según el criterio $\Delta t\le\dfrac{(\Delta x)^2}{2D+k(\Delta x)^2}$? Dé los perfiles en $t=0.4$, $0.8$, $1.6$ y $3.2$.
""", CH + "problema 32.1, p. 720 (sección 32.1, pp. 711--714, ecuaciones 32.5, 32.7 y 32.10).",
r"""
a) Con $\Delta x=2.5$: $D/(U\Delta x)=0.8$ y $k\Delta x/U=0.5$, y el sistema es el del libro (diagonal $5.35,\,2.1,\dots$; lado derecho $325$). Su solución es $""" + vec_t(c25b, 2) + r"""$.

b) Con $\Delta x=1.25$ hay 9 incógnitas ($x=0,1.25,\dots,10$); $D/(U\Delta x)=1.6$, $k\Delta x/U=0.25$:
""" + tridiag_tex(A25, r25, d=4, incog=[f"c_{i}" for i in range(9)]) + tabla([("x", list(x25)), (r"c\ (\Delta x=1.25)", list(c25)), (r"c\ (\Delta x=2.5)", [num(c25b[i // 2], 2) if i % 2 == 0 else "" for i in range(9)])], d=2) + r"""
En los puntos comunes los resultados difieren en menos de """ + num(max(abs(c25[::2] - c25b)), 2) + r""": la malla de $\Delta x=2.5$ ya era razonable. Ambas cumplen el criterio de estabilidad estática $\Delta x\le2D/U=4$.

c) $\Delta t\le\dfrac{1.5625}{4+0.2(1.5625)}=""" + num(dtl25, 4) + r"""$; se usa $\Delta t=0.1$. En los extremos se usan los mismos nodos imaginarios: $c_{-1}=c_1+\dfrac{2\Delta xU}{D}(c_{en}-c_0)$ y $c_{n+1}=c_{n-1}$.
""" + tabla([("x", list(x25))] + [(f"t={t}", list(tr25[t])) for t in (0.4, 0.8, 1.6, 3.2)] + [(r"\text{estac.}", list(c25))], d=2) + r"""
Al comienzo solo sube la concentración cerca de la entrada; el frente avanza con el flujo y se dispersa, y hacia $t\approx20$ el perfil prácticamente coincide con el estado estacionario (diferencia máxima de """ + num(abs(tr25[20.0] - c25).max(), 2) + r"""; en $t=40$ es menor que $10^{-6}$). Es el comportamiento de la figura 32.3 del libro.
""")

# 26. Burden 12.2 ej. 18: barra con generación de calor
l26, K26, rho26, C26, r26 = 1.5, 1.04, 10.6, 0.056, 5.0
S26 = r26 / (rho26 * C26); h26, k26 = 0.15, 0.0225; lam26 = k26 / (K26 * h26 ** 2)
x26 = h26 * np.arange(1, 10); nod26, L26, g26 = operador(9, ("D", Z), ("D", Z), h26)
F26 = lambda t: k26 * S26 * np.ones(9)
P26 = {m: parabolica(m, np.sin(np.pi * x26 / l26), lam26, k26, 200, L26, g26, fuente=F26) for m in ("implicito", "cn")}
est26 = S26 * K26 * x26 * (l26 - x26) / 2
assert np.allclose(P26["cn"][-1], est26, atol=1e-6) and np.allclose(P26["implicito"][-1], est26, atol=1e-6)
pasos26 = [10, 20, 50]
ej("Burden 12.2 ej. 18",
r"""
La temperatura $u(x,t)$ de una barra delgada con generación interna de calor (por ejemplo, por resistencia eléctrica) se modela, según Burden y Faires, con
\[
\frac{\partial^2u}{\partial x^2}+\frac{Kr}{\rho C}=K\frac{\partial u}{\partial t},\qquad 0<x<l,\ t>0,
\]
con $l=1.5$ cm, $K=1.04$ cal/(cm$\cdot$°C$\cdot$s), $\rho=10.6$ g/cm$^3$, $C=0.056$ cal/(g$\cdot$°C) y $r=5.0$ cal/(cm$^3\cdot$s). Los extremos están a 0~°C y $u(x,0)=\sin(\pi x/l)$.

a) Escriba la ecuación en la forma $u_t=\alpha^2u_{xx}+S$ y calcule $\lambda$ para $h=0.15$ y $k=0.0225$. ¿Puede usarse el método explícito?

b) Aproxime la temperatura con los métodos implícito y de Crank-Nicolson (con el término fuente, como en el ejercicio 15 de Burden) en $t=0.225$, $0.45$ y $1.125$ s.

c) ¿A qué distribución tiende la temperatura? Calcule la temperatura máxima de estado estacionario.
""", BU + "ejercicio 18 del conjunto 12.2, p. 738 (el libro no fija los tiempos de salida).",
r"""
a) Al dividir entre $K$: $u_t=\dfrac1K u_{xx}+\dfrac{r}{\rho C}$, con $\alpha^2=1/K=""" + num(1 / K26, 4) + r"""$ y $S=r/(\rho C)=5/0.5936=""" + num(S26, 4) + r"""$~°C/s. $\lambda=\alpha^2k/h^2=\dfrac{0.0225}{1.04(0.0225)}=""" + num(lam26, 4) + r"""$, mayor que $\frac12$: el explícito sería inestable; hay que usar un método implícito.

b) Se suma $kS$ al lado derecho de cada ecuación. Temperaturas (°C) en algunos nodos:
""" + tabla([("t", [num(p * k26, 3) for p in pasos26 for m in (0, 1)]), (r"\text{método}", [r"\text{implícito}", r"\text{CN}"] * 3)]
             + [(f"u({num(x26[i], 2)})", [P26[m][p][i] for p in pasos26 for m in ("implicito", "cn")]) for i in (1, 4, 7)], d=4) + r"""
El pulso inicial senoidal se disipa mientras la generación de calor eleva la temperatura; los dos métodos dan resultados muy parecidos.

c) En estado estacionario $u''=-\dfrac{Kr}{\rho C}$ con $u(0)=u(l)=0$:
\[
u(x)=\frac{Kr}{2\rho C}\,x(l-x),\qquad u_{\max}=u(l/2)=\frac{Kr\,l^2}{8\rho C}=""" + num(est26.max(), 4) + r"""~\text{°C}.
\]
Después de 200 pasos ($t=4.5$ s) los dos métodos coinciden con esta parábola en los nodos (la diferencia centrada es exacta para un polinomio de grado 2).
""")

# 27. Burden 12.2 ej. 19: cilindro con calentamiento y enfriamiento
def cilindro(K=0.1, k=0.5, h=0.1, N=20):
    mu = 4 * K * k / h ** 2; r = 0.5 + h * np.arange(6); T = 200 * (r - 0.5); A = np.zeros((4, 4))
    for j in range(N):
        t1 = (j + 1) * k; b = T[1:5].copy()
        for a in range(4):
            i = a + 1; lo = -mu * (1 - h / (2 * r[i])); up = -mu * (1 + h / (2 * r[i])); A[a, a] = 1 + 2 * mu
            if a > 0: A[a, a - 1] = lo
            else: b[a] -= lo * t1
            if a < 3: A[a, a + 1] = up
            else: b[a] -= up * (100 + 40 * t1)
        T = np.concatenate(([t1], np.linalg.solve(A, b), [100 + 40 * t1]))
    return r, T, A, mu
r27, T27, A27, mu27 = cilindro()
f27 = 10.7 * T27 * r27; I27 = 0.1 * (f27.sum() - (f27[0] + f27[-1]) / 2)
for a, b in zip(T27[1:5], [137.6753, 245.9678, 340.2862, 424.1537]):
    cerca(a, b, 6e-5)
cerca(I27, 1242.537, 6e-4)
ej("Burden 12.2 ej. 19",
r"""
Sagar y Payne analizan un cilindro sometido alternadamente a calentamiento y enfriamiento con la ecuación
\[
\frac{\partial^2T}{\partial r^2}+\frac1r\frac{\partial T}{\partial r}=\frac1{4K}\frac{\partial T}{\partial t},\qquad \frac12<r<1,\ t>0,
\]
donde $r$ es la distancia radial y $K$ un coeficiente de difusividad.

a) Aproxime $T(r,10)$ con el método implícito modificado para incluir el término $\frac1r\frac{\partial T}{\partial r}$, con $K=0.1$, $k=\Delta t=0.5$ y $h=\Delta r=0.1$, si $T(1,t)=100+40t$, $T(\frac12,t)=t$ para $0\le t\le10$ y $T(r,0)=200(r-0.5)$.

b) Con esa distribución calcule la deformación $I=\displaystyle\int_{0.5}^1\alpha T(r,10)\,r\,dr$, con $\alpha=10.7$, por la regla del trapecio compuesta con $n=5$.
""", BU + "ejercicio 19 del conjunto 12.2, pp. 738--739 (respuesta en p. 859).",
r"""
a) Con diferencias centradas para $T_{rr}$ y $T_r$ en el nivel $j+1$ y $\mu=4Kk/h^2=""" + num(mu27, 0) + r"""$:
\[
-\mu\left(1-\frac h{2r_i}\right)T_{i-1}^{j+1}+(1+2\mu)\,T_i^{j+1}-\mu\left(1+\frac h{2r_i}\right)T_{i+1}^{j+1}=T_i^j,\qquad r_i=0.6,\,0.7,\,0.8,\,0.9,
\]
donde $T_0^{j+1}=t_{j+1}$ y $T_5^{j+1}=100+40t_{j+1}$ pasan al lado derecho. La matriz (igual en todos los pasos) es
\[
""" + bmat(A27, 4) + r""".
\]
Ya no es simétrica: el término $\frac1r\frac{\partial T}{\partial r}$ pesa más al vecino exterior. Tras 20 pasos:
""" + tabla([("r", list(r27)), ("T(r,10)", list(T27))], d=4) + r"""
Coincide con el libro: $137.6753$, $245.9678$, $340.2862$ y $424.1537$.

b) $I\approx\dfrac{0.1}2\left[f(0.5)+2\displaystyle\sum_{i=1}^4f(r_i)+f(1)\right]$ con $f=10.7\,T\,r$: $I=""" + num(I27, 3) + r"""$, igual al del libro (1242.537).
""")

# ================================================================== IDA (ejercicios 28 a 31)
def ida(n, abajo, arriba, izq, der, lam, pasos, recientes=False):
    """Método IDA (Chapra, ecs. 30.20 y 30.22) en una placa con n x n nodos interiores.
    recientes=True usa, en cada línea, los valores ya calculados de la línea anterior
    (así se obtienen las cifras del ejemplo 30.5 del libro). Devuelve [(T^{l+1/2}, T^{l+1})]."""
    T = placa(n + 1, n + 1, abajo, arriba, izq, der)
    A = 2 * (1 + lam) * np.eye(n) - lam * (np.eye(n, k=1) + np.eye(n, k=-1))
    res = []
    for _ in range(pasos):
        H = T.copy()
        for i in range(1, n + 1):                           # implícito en y
            v = H[i - 1, 1:-1] if recientes else T[i - 1, 1:-1]
            r = lam * v + 2 * (1 - lam) * T[i, 1:-1] + lam * T[i + 1, 1:-1]
            r[0] += lam * T[i, 0]; r[-1] += lam * T[i, -1]
            H[i, 1:-1] = np.linalg.solve(A, r)
        Tn = H.copy()
        for j in range(1, n + 1):                           # implícito en x
            v = Tn[1:-1, j - 1] if recientes else H[1:-1, j - 1]
            r = lam * v + 2 * (1 - lam) * H[1:-1, j] + lam * H[1:-1, j + 1]
            r[0] += lam * H[0, j]; r[-1] += lam * H[-1, j]
            Tn[1:-1, j] = np.linalg.solve(A, r)
        T = Tn; res.append((H, T.copy()))
    return res
lam28 = 0.835 * 10 / 100
R28 = ida(3, 0, 100, 75, 50, lam28, 30)
R28b = ida(3, 0, 100, 75, 50, lam28, 30, recientes=True)
A28 = 2 * (1 + lam28) * np.eye(3) - lam28 * (np.eye(3, k=1) + np.eye(3, k=-1))
b28 = np.array([lam28 * 75 + lam28 * 0, lam28 * 75, lam28 * 75 + lam28 * 100])
assert np.allclose(np.round(np.linalg.solve(A28, b28), 4), [3.016, 3.2708, 6.8692])
assert np.allclose(np.round(R28b[0][0][1:-1, 1:-1], 4), [[3.016, 3.2708, 6.8692], [0.1274, 0.29, 4.1291], [2.0181, 2.2477, 6.0256]])
fig28 = {100: [[60.76, 52.57, 53.02], [41.09, 27.20, 31.94], [28.56, 14.57, 20.73]],
         200: [[72.82, 68.17, 64.12], [55.26, 45.32, 44.86], [37.40, 25.72, 28.69]],
         300: [[76.54, 73.29, 67.68], [60.30, 52.25, 49.67], [40.82, 30.43, 31.96]]}
for t, M in fig28.items():   # filas de arriba hacia abajo, columnas de izquierda a derecha
    assert np.allclose(R28b[t // 10 - 1][1][1:-1, 1:-1][:, ::-1].T, M, atol=0.011), t
dtexp28 = (100 + 100) / (8 * 0.835)
ej("Chapra ej. 30.5 (IDA, primer medio paso)",
r"""
La placa de aluminio de $40\times40$ cm de los ejemplos 29.1 y 29.2 de Chapra y Canale ($k=0.835$ cm$^2$/s, $\Delta x=\Delta y=10$ cm, $3\times3$ nodos interiores) está a 0~°C en $t=0$, y sus bordes se llevan de inmediato a 100~°C (arriba), 0~°C (abajo), 75~°C (izquierda) y 50~°C (derecha). Se resuelve $\dfrac{\partial T}{\partial t}=k\left(\dfrac{\partial^2T}{\partial x^2}+\dfrac{\partial^2T}{\partial y^2}\right)$ con el método implícito de dirección alternante (IDA) y $\Delta t=10$ s. En el primer medio paso ($t=5$ s) la derivada en $x$ es explícita y la de $y$ implícita:
\[
-\lambda T_{i,j-1}^{l+1/2}+2(1+\lambda)\,T_{i,j}^{l+1/2}-\lambda T_{i,j+1}^{l+1/2}=\lambda T_{i-1,j}^{l}+2(1-\lambda)\,T_{i,j}^{l}+\lambda T_{i+1,j}^{l},\qquad \lambda=\frac{k\,\Delta t}{(\Delta x)^2}.
\]
a) Calcule $\lambda$ y escriba el sistema tridiagonal de la columna $i=1$ (nodos $(1,1)$, $(1,2)$ y $(1,3)$).

b) Resuélvalo.

c) ¿Por qué el método conduce a sistemas tridiagonales? ¿Qué tamaño tendría el sistema de Crank-Nicolson aplicado directamente a la placa?

d) El método explícito en dos dimensiones es estable si $\Delta t\le\dfrac18\,\dfrac{(\Delta x)^2+(\Delta y)^2}{k}$. ¿Cuál es el límite aquí?
""", CH + "ejemplo 30.5 y ecuación 30.20, pp. 687--689 (criterio explícito, p. 687).",
r"""
a) $\lambda=0.835(10)/10^2=""" + num(lam28, 4) + r"""$ y $2(1+\lambda)=""" + num(2 * (1 + lam28), 3) + r"""$. En $t=0$ los nodos interiores valen 0, así que el lado derecho solo tiene los bordes: el vecino izquierdo de la columna 1 es el borde a 75~°C ($\lambda\cdot75=""" + num(lam28 * 75, 4) + r"""$), y en $(1,3)$ se suma además el borde superior ($\lambda\cdot100=""" + num(lam28 * 100, 2) + r"""$):
""" + tridiag_tex(A28, b28, d=4, incog=["T_{1,1}", "T_{1,2}", "T_{1,3}"]) + r"""
b) $T_{1,1}=""" + num(np.linalg.solve(A28, b28)[0], 4) + r"""$, $T_{1,2}=""" + num(np.linalg.solve(A28, b28)[1], 4) + r"""$, $T_{1,3}=""" + num(np.linalg.solve(A28, b28)[2], 4) + r"""$~°C, como en el libro.

c) En cada medio paso solo una dirección es implícita: las incógnitas de una ecuación están en la misma columna (primer medio paso) o en la misma fila (segundo), y se resuelve un sistema tridiagonal de 3 incógnitas por línea, con el algoritmo de Thomas. Crank-Nicolson directo daría un sistema de $9\times9$ (en general $n^2\times n^2$) que ya no es tridiagonal, porque cada nodo se acopla con vecinos en las dos direcciones.

d) $\Delta t\le\dfrac{100+100}{8(0.835)}=""" + num(dtexp28, 2) + r"""$ s, es decir, $\lambda\le\frac14$. Con $\Delta t=10$ s ($\lambda=0.0835$) aquí también serviría el explícito; la ventaja del IDA es que es incondicionalmente estable y permite pasos grandes en mallas finas.
""")

H28, T28 = R28[0]; H28b, T28b = R28b[0]
ej("Chapra ej. 30.5 (IDA, paso completo)",
r"""
Para la placa del ejemplo 30.5 de Chapra y Canale (aluminio, $40\times40$ cm, $\Delta x=10$ cm, $k=0.835$ cm$^2$/s, inicialmente a 0~°C; bordes a 100~°C arriba, 0~°C abajo, 75~°C a la izquierda y 50~°C a la derecha; $\Delta t=10$ s, $\lambda=0.0835$):

a) Escriba las ecuaciones de los dos medios pasos del método IDA y explique por qué se alterna la dirección implícita.

b) Con Python, complete el primer paso (los nueve nodos en $t=5$ y $t=10$ s).

c) El libro obtiene, para la segunda columna en $t=5$ s, $T_{2,1}=0.1274$, $T_{2,2}=0.2900$, $T_{2,3}=4.1291$. Compare con su resultado y explique la diferencia.

d) Compare el costo por paso con el de Crank-Nicolson aplicado directamente a una placa de $n\times n$ nodos interiores.
""", CH + "ejemplo 30.5, ecuaciones 30.19 a 30.22 y figura 30.11, pp. 687--689.",
r"""
a) Primer medio paso ($x$ explícita, $y$ implícita):
\[
-\lambda T_{i,j-1}^{l+1/2}+2(1+\lambda)T_{i,j}^{l+1/2}-\lambda T_{i,j+1}^{l+1/2}=\lambda T_{i-1,j}^{l}+2(1-\lambda)T_{i,j}^{l}+\lambda T_{i+1,j}^{l};
\]
segundo medio paso ($x$ implícita, $y$ explícita):
\[
-\lambda T_{i-1,j}^{l+1}+2(1+\lambda)T_{i,j}^{l+1}-\lambda T_{i+1,j}^{l+1}=\lambda T_{i,j-1}^{l+1/2}+2(1-\lambda)T_{i,j}^{l+1/2}+\lambda T_{i,j+1}^{l+1/2}.
\]
Cada medio paso, por sí solo, trata una dirección de forma explícita y otra implícita; al alternarlas, el sesgo de un medio paso se compensa en el siguiente y el método completo es de segundo orden e incondicionalmente estable.

b) Con la formulación anterior (filas de arriba hacia abajo, columnas $i=1,2,3$):
\[
T^{5}=""" + bmat(H28[1:-1, 1:-1][:, ::-1].T, 4) + r""",\qquad T^{10}=""" + bmat(T28[1:-1, 1:-1][:, ::-1].T, 4) + r""".
\]
c) La primera columna coincide con el libro, pero en la segunda el libro da valores mayores. El libro, al armar el lado derecho de la columna 2, usa como vecino izquierdo los valores de la columna 1 ya calculados en $t=5$ s (y lo mismo en el segundo medio paso, fila por fila), en lugar de los de $t=0$ que indica la ecuación 30.20. Con esa variante se reproducen todas las cifras del ejemplo ($T_{2,1}=""" + num(H28b[2, 1], 4) + r"""$ y, en $t=10$ s, $T_{1,2}=""" + num(T28b[1, 2], 4) + r"""$) y de la figura 30.12. Las dos versiones son estables y tienden al mismo estado estacionario; en $t=300$ s difieren en menos de """ + num(abs(R28[29][1] - R28b[29][1]).max(), 2) + r"""~°C.

d) El IDA resuelve $2n$ sistemas tridiagonales de orden $n$ por paso, del orden de $16n^2$ operaciones con Thomas: proporcional al número de nodos, como un método explícito. Crank-Nicolson directo exige resolver un sistema de $n^2$ incógnitas con matriz de banda (ancho $n$), de unas $n^4$ operaciones por eliminación, o un método iterativo en cada paso.
""")

out30 = programa("U7-ida.py", r'''
# Método implícito de dirección alternante (IDA) para una placa calentada
# (Chapra, problema 30.12; ejemplo 30.5)
import numpy as np


def thomas(a, b, c, r):
    """Sistema tridiagonal con diagonales constantes a (sub), b (diag), c (super)."""
    n = len(r)
    f = np.full(n, float(b)); r = np.array(r, float); e = np.zeros(n)
    for i in range(1, n):
        e[i] = a / f[i - 1]
        f[i] -= e[i] * c
        r[i] -= e[i] * r[i - 1]
    x = np.zeros(n)
    x[-1] = r[-1] / f[-1]
    for i in range(n - 2, -1, -1):
        x[i] = (r[i] - c * x[i + 1]) / f[i]
    return x


def ida(n, abajo, arriba, izq, der, k, dx, dt, tf, recientes=False):
    """Placa cuadrada con n x n nodos interiores y bordes a temperatura fija.
    T[i, j]: i en x (columnas), j en y (filas). Inicialmente a 0."""
    lam = k * dt / dx**2
    T = np.zeros((n + 2, n + 2))
    T[:, 0], T[:, -1], T[0, 1:-1], T[-1, 1:-1] = abajo, arriba, izq, der
    for _ in range(round(tf / dt)):
        H = T.copy()                          # primer medio paso: y implícita
        for i in range(1, n + 1):
            vec = H[i - 1, 1:-1] if recientes else T[i - 1, 1:-1]
            r = lam * vec + 2 * (1 - lam) * T[i, 1:-1] + lam * T[i + 1, 1:-1]
            r[0] += lam * T[i, 0]; r[-1] += lam * T[i, -1]
            H[i, 1:-1] = thomas(-lam, 2 * (1 + lam), -lam, r)
        N = H.copy()                          # segundo medio paso: x implícita
        for j in range(1, n + 1):
            vec = N[1:-1, j - 1] if recientes else H[1:-1, j - 1]
            r = lam * vec + 2 * (1 - lam) * H[1:-1, j] + lam * H[1:-1, j + 1]
            r[0] += lam * H[0, j]; r[-1] += lam * H[-1, j]
            N[1:-1, j] = thomas(-lam, 2 * (1 + lam), -lam, r)
        T = N
    return T


def mostrar(T):
    """Nodos interiores, fila superior primero (como la figura 30.12)."""
    for fila in T[1:-1, 1:-1].T[::-1]:
        print("   " + "  ".join(f"{v:7.2f}" for v in fila))


placa = dict(n=3, abajo=0, arriba=100, izq=75, der=50, k=0.835, dx=10, dt=10)
for recientes, nombre in [(True, "como en el libro (valores recientes)"),
                          (False, "IDA estándar (ecs. 30.20 y 30.22)")]:
    print(nombre)
    for tf in (100, 200, 300):
        print(f" t = {tf} s")
        mostrar(ida(**placa, tf=tf, recientes=recientes))
print("t = 3000 s (estado estacionario)")
mostrar(ida(**placa, tf=3000))
''')
assert "60.76" in out30 and "76.54" in out30 and "42.86" in out30 and "69.64" in out30
ej("Chapra 30.12",
r"""
Escriba en Python un programa para el método implícito de dirección alternante (IDA) en una placa cuadrada con bordes a temperatura fija, que resuelva en cada medio paso los sistemas tridiagonales con el algoritmo de Thomas.

a) Pruébelo duplicando el ejemplo 30.5 de Chapra y Canale: placa de aluminio de $40\times40$ cm ($k=0.835$ cm$^2$/s), $\Delta x=10$ cm, $\Delta t=10$ s, inicialmente a 0~°C, con bordes a 100~°C (arriba), 0~°C (abajo), 75~°C (izquierda) y 50~°C (derecha). Muestre las temperaturas en $t=100$, $200$ y $300$ s (figura 30.12 del libro).

b) Agregue una opción para calcular cada línea con los valores más recientes de la línea anterior, como hace el libro, y compare las dos versiones.

c) Avance hasta $t=3000$ s y compare con la solución de estado estacionario del ejemplo 29.1, que con Liebmann y $\varepsilon_s=1$~\% da $T_{11}=43.00$ y $T_{33}=69.71$.
""", CH + "problema 30.12, p. 690 (ejemplo 30.5 y figura 30.12, pp. 688--689; ejemplo 29.1, p. 666).",
codigo("U7-ida.py") + salida("U7-ida.py") + r"""
a) y b) Con la opción \texttt{recientes=True} se reproduce la figura 30.12 (por ejemplo, 60.76, 52.57 y 53.02 en la fila superior en $t=100$ s). El IDA estándar, que usa en el lado derecho solo valores del nivel de tiempo anterior, da temperaturas algo menores al principio, porque el calor de los bordes tarda un medio paso más en pasar de una línea a la siguiente; la diferencia se reduce con el tiempo.

c) En $t=3000$ s la placa ya está en estado estacionario: $T_{11}=42.86$ y $T_{33}=69.64$, que son los valores exactos del sistema de Laplace de la placa. El ejemplo 29.1 da 43.00 y 69.71 porque Liebmann se detuvo con $\varepsilon_s=1$~\%. La solución transitoria tiende a la de la ecuación de Laplace con los mismos bordes.
""")

# 31. Chapra 30.6: placa del problema 29.2
R31 = ida(3, 0, 120, 60, 50, lam28, 400)
fin31 = R31[-1][1]
M31 = Malla(4, 4, interiores(4, 4), regla_laplace, placa(4, 4, 0, 120, 60, 50))
S31 = M31.directa()
assert np.allclose(fin31[1:-1, 1:-1], S31[1:-1, 1:-1], atol=1e-6)
dif31 = [abs(R31[s][1][1:-1, 1:-1] - S31[1:-1, 1:-1]).max() for s in range(400)]
t31 = 10 * (next(s for s in range(400) if dif31[s] < 0.5) + 1)
sel31 = [9, 19, 29, 59]
ej("Chapra 30.6",
r"""
Repita el ejemplo 30.5 de Chapra y Canale (método IDA, placa de aluminio de $40\times40$ cm, $k=0.835$ cm$^2$/s, $\Delta x=10$ cm, $\Delta t=10$ s, inicialmente a 0~°C) para la placa del problema 29.2: borde superior a 120~°C, izquierdo a 60~°C, derecho a 50~°C e inferior a 0~°C.

a) Calcule las temperaturas en $t=100$, $200$, $300$ y $600$ s.

b) ¿Cuánto tarda la placa en llegar a menos de 0.5~°C del estado estacionario en todos los nodos? Compare el estado final con la solución de la ecuación de Laplace.

c) Estime con la escala de tiempo $L^2/k$ si el resultado es razonable.
""", CH + "problema 30.6, p. 690 (ejemplo 30.5, pp. 688--689; problema 29.2, p. 676).",
r"""
a) Con el IDA estándar (ecuaciones 30.20 y 30.22), temperaturas en °C (fila superior primero, columnas $i=1,2,3$):
\[
\begin{array}{cc}
t=100\text{ s} & t=200\text{ s}\\[2pt]
""" + " & ".join(bmat(R31[s][1][1:-1, 1:-1][:, ::-1].T, 2) for s in sel31[:2]) + r"""\\[6pt]
t=300\text{ s} & t=600\text{ s}\\[2pt]
""" + " & ".join(bmat(R31[s][1][1:-1, 1:-1][:, ::-1].T, 2) for s in sel31[2:]) + r"""
\end{array}
\]
b) La diferencia máxima con el estado estacionario baja de 0.5~°C a los """ + str(t31) + r""" s. El estado final coincide con la solución directa de la ecuación de Laplace (la del problema 29.2):
\[
T_{\infty}=""" + bmat(S31[1:-1, 1:-1][:, ::-1].T, 2) + r""".
\]
c) $L^2/k=40^2/0.835\approx1900$ s. El modo más lento decae como $e^{-2\pi^2kt/L^2}$, con constante de tiempo $L^2/(2\pi^2k)\approx""" + num(1600 / (2 * np.pi ** 2 * 0.835), 0) + r"""$ s; reducir una diferencia inicial de unos 100~°C a 0.5~°C requiere unas $\ln(200)\approx5.3$ constantes de tiempo, del orden de 500 s, coherente con el resultado. (Con una malla tan gruesa el modo más lento de la malla decae algo más rápido que el continuo.)
""")

# ------------------------------------------------------------------ SALIDA
if __name__ == "__main__":
    escribir(EJ, BANCO, "pa", "EDP parabólicas: ecuación de calor, explícito, implícito, Crank-Nicolson e IDA",
             {"basico": [1, 2, 3, 4, 5, 6], "intermedio": [7, 8, 9, 10, 11, 12, 28],
              "avanzado": [13, 14, 15, 16, 17, 29], "codigo": [18, 19, 20, 21, 22, 30],
              "aplicacion": [23, 24, 25, 26, 27, 31]}, "gen_parabolicas.py")
    print(len(EJ), "ejercicios")
