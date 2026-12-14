"""Genera bancos/U7-hiperbolicas (ejercicios.tex y niveles.tex) y ejecuta los programas de codigo/.
Ejecutar: python3 verificacion/U7/gen_hiperbolicas.py
Todas las cifras se calculan aquí con NumPy (método explícito de diferencias finitas para la
ecuación de onda). Se comprobaron contra el ejemplo 1 (tabla 12.6) y las respuestas del conjunto
12.3 de Burden (ejercicios 1, 3 y 5; en el 7b la respuesta del libro no se reproduce)."""
import math
import os
import re
import numpy as np
from lib7 import *
import lib7

_num = num
def num(x, d=4):
    """Como num de lib, pero sin notación e."""
    s = _num(x, d)
    return sig(x, 3) if "e" in s else s
lib7.num = num

BANCO = "U7-hiperbolicas"
CARPETA = f"{RAIZ}/bancos/{BANCO}/codigo"
os.makedirs(CARPETA, exist_ok=True)
SAU = "Sauer, \\emph{Análisis numérico}, 2.ª ed., "
EJ = []
def ej(com, enun, fuente, sol):
    EJ.append((com, enun.strip(), fuente, sol.strip()))
def codigo(f):
    return r"\VerbatimInput[fontsize=\small,frame=single]{\RaizBanco bancos/" + BANCO + "/codigo/" + f + "}"
def salida(f):
    return r"\VerbatimInput[fontsize=\small,frame=lines,label=Salida]{\RaizBanco bancos/" + BANCO + "/codigo/" + f.replace(".py", "-salida.txt") + "}"
def cerca(a, b, tol):
    assert abs(a - b) <= tol, (a, b)
def programa(nombre, texto):
    with open(f"{CARPETA}/{nombre}", "w") as f:
        f.write(texto.lstrip())
    return ejecutar(CARPETA, nombre)
def vec_t(v, d=6):
    return "(" + r",\allowbreak\ ".join(num(x, d) for x in v) + ")"
pi = np.pi
Z = lambda x: 0 * x

ONDA = r"""\[
w_{i,j+1}=2(1-\lambda^2)\,w_{i,j}+\lambda^2\left(w_{i+1,j}+w_{i-1,j}\right)-w_{i,j-1},\qquad \lambda=\frac{\alpha k}{h}
\]"""
PRIMER = r"""\[
w_{i,1}=(1-\lambda^2)\,f(x_i)+\frac{\lambda^2}{2}\left[f(x_{i+1})+f(x_{i-1})\right]+k\,g(x_i)
\]"""

def onda(f, g, alpha, l, m, k, N, izq=lambda t: 0.0, der=lambda t: 0.0, neumann=False, primer="burden"):
    """Método explícito (Burden, algoritmo 12.4; Sauer, ecs. 8.30 y 8.32). Devuelve x, W[j, i] y λ.
    izq/der: valores de frontera en función de t. neumann=True: du/dx = 0 en x = l (nodo imaginario).
    primer='burden' usa la ec. 12.25; 'simple', la ec. 12.24 (w_i1 = w_i0 + k g)."""
    h = l / m; lam = alpha * k / h; x = h * np.arange(m + 1); W = np.zeros((N + 1, m + 1))
    W[0] = f(x); W[0, 0] = izq(0.0)
    if not neumann:
        W[0, -1] = der(0.0)
    w0 = W[0]
    if primer == "burden":
        W[1, 1:-1] = (1 - lam ** 2) * w0[1:-1] + lam ** 2 / 2 * (w0[2:] + w0[:-2]) + k * g(x[1:-1])
    else:
        W[1, 1:-1] = w0[1:-1] + k * g(x[1:-1])
    W[1, 0] = izq(k)
    W[1, -1] = (1 - lam ** 2) * w0[-1] + lam ** 2 * w0[-2] + k * g(x[-1:])[0] if neumann else der(k)
    for j in range(1, N):
        W[j + 1, 1:-1] = 2 * (1 - lam ** 2) * W[j, 1:-1] + lam ** 2 * (W[j, 2:] + W[j, :-2]) - W[j - 1, 1:-1]
        W[j + 1, 0] = izq((j + 1) * k)
        W[j + 1, -1] = (2 * (1 - lam ** 2) * W[j, -1] + 2 * lam ** 2 * W[j, -2] - W[j - 1, -1]) if neumann else der((j + 1) * k)
    return x, W, lam

def malla_tex(x, W, filas, d=6, nx=None):
    """Tabla: columnas = nodos interiores, filas = niveles de tiempo indicados."""
    cols = [(r"j", [str(j) for j in filas])]
    for i in range(1, len(x) - 1):
        cols.append((f"w_{{{i},j}}", [W[j, i] for j in filas]))
    return tabla(cols, d=d)

# ================================================================== BÁSICO
# 1. Sauer 8.2 ej. 1: comprobar soluciones
ej("Sauer 8.2 ej. 1",
r"""
a) Clasifique la ecuación $u_{tt}=c^2u_{xx}$ ($c>0$) con el discriminante $B^2-4AC$.

b) Compruebe que las funciones dadas son soluciones de la ecuación de onda y cumplen las condiciones iniciales y de frontera indicadas en $0\le x\le1$, $0\le t\le1$:

(i) $u(x,t)=\sin\pi x\cos4\pi t$, con $u_{tt}=16u_{xx}$, $u(x,0)=\sin\pi x$, $u_t(x,0)=0$, $u(0,t)=u(1,t)=0$;

(ii) $u(x,t)=e^{-x-2t}$, con $u_{tt}=4u_{xx}$, $u(x,0)=e^{-x}$, $u_t(x,0)=-2e^{-x}$, $u(0,t)=e^{-2t}$, $u(1,t)=e^{-1-2t}$;

(iii) $u(x,t)=\ln(1+x+t)$, con $u_{tt}=u_{xx}$, $u(x,0)=\ln(1+x)$, $u_t(x,0)=1/(1+x)$, $u(0,t)=\ln(1+t)$, $u(1,t)=\ln(2+t)$.

c) ¿Cuántas condiciones iniciales necesita la ecuación de onda y por qué?
""", SAU + "ejercicio 1 de la sección 8.2, p. 396 (clasificación, p. 393).",
r"""
a) Escrita como $c^2u_{xx}-u_{tt}=0$: $A=c^2$, $B=0$, $C=-1$, y $B^2-4AC=4c^2>0$: es hiperbólica.

b) (i) $u_{tt}=-16\pi^2\sin\pi x\cos4\pi t$ y $u_{xx}=-\pi^2\sin\pi x\cos4\pi t$, de modo que $u_{tt}=16u_{xx}$. En $t=0$: $u=\sin\pi x$ y $u_t=-4\pi\sin\pi x\sin0=0$; en $x=0$ y $x=1$, $\sin\pi x=0$.

(ii) $u_{tt}=4e^{-x-2t}$ y $u_{xx}=e^{-x-2t}$: $u_{tt}=4u_{xx}$. $u(x,0)=e^{-x}$, $u_t=-2e^{-x-2t}\Rightarrow u_t(x,0)=-2e^{-x}$; $u(0,t)=e^{-2t}$, $u(1,t)=e^{-1-2t}$.

(iii) $u_t=u_x=\dfrac1{1+x+t}$ y $u_{tt}=u_{xx}=-\dfrac1{(1+x+t)^2}$. $u(x,0)=\ln(1+x)$, $u_t(x,0)=1/(1+x)$, $u(0,t)=\ln(1+t)$, $u(1,t)=\ln(2+t)$.

c) Dos: la ecuación es de segundo orden en $t$, así que, como en una EDO de segundo orden, se necesitan la posición inicial $u(x,0)=f(x)$ y la velocidad inicial $u_t(x,0)=g(x)$. La ecuación de calor, de primer orden en $t$, solo necesita $u(x,0)$.
""")

# 2. Sauer 8.2 ej. 3 y 4: soluciones de d'Alembert
ej("Sauer 8.2 ej. 3 y 4",
r"""
a) Compruebe que $u_1(x,t)=\sin\alpha x\cos c\alpha t$ y $u_2(x,t)=e^{x+ct}$ son soluciones de $u_{tt}=c^2u_{xx}$.

b) Demuestre que si $s(x)$ es dos veces diferenciable, $u(x,t)=s(\alpha x+c\alpha t)$ es solución de la ecuación de onda. ¿Qué representa físicamente? ¿Hacia dónde se desplaza?

c) Muestre que también $s(x-ct)$ es solución y escriba la solución general de d'Alembert.
""", SAU + "ejercicios 3 y 4 de la sección 8.2, p. 397.",
r"""
a) $u_1$: $(u_1)_{tt}=-c^2\alpha^2\sin\alpha x\cos c\alpha t$ y $(u_1)_{xx}=-\alpha^2\sin\alpha x\cos c\alpha t$, así que $(u_1)_{tt}=c^2(u_1)_{xx}$. $u_2$: $(u_2)_{tt}=c^2e^{x+ct}=c^2(u_2)_{xx}$.

b) Con $z=\alpha x+c\alpha t$ y la regla de la cadena: $u_{tt}=c^2\alpha^2s''(z)$ y $u_{xx}=\alpha^2s''(z)$, luego $u_{tt}=c^2u_{xx}$. Como $u$ es constante sobre las rectas $x+ct=\text{cte}$, el perfil $s$ se traslada sin cambiar de forma hacia la izquierda (hacia $x$ decreciente) con velocidad $c$: es una onda viajera.

c) Para $u=s(x-ct)$: $u_{tt}=c^2s''$ y $u_{xx}=s''$. Es una onda que viaja hacia la derecha. La solución general es $u(x,t)=F(x+ct)+G(x-ct)$; con $u(x,0)=f$ y $u_t(x,0)=g$ se obtiene la fórmula de d'Alembert,
\[
u(x,t)=\frac{f(x-ct)+f(x+ct)}2+\frac1{2c}\int_{x-ct}^{x+ct}g(s)\,ds .
\]
""")

# 3. Burden 12.3 ej. 1 (a mano, λ = 1)
x3, W3, lam3 = onda(lambda x: np.sin(pi * x), Z, 1, 1, 4, 0.25, 4)
assert np.allclose(np.round(W3[4, 1:4], 7), [-0.7071068, -1, -0.7071068])
ej("Burden 12.3 ej. 1",
r"""
Aproxime la solución de la ecuación de onda
\[
\frac{\partial^2u}{\partial t^2}-\frac{\partial^2u}{\partial x^2}=0,\qquad 0<x<1,\ t>0;
\]
\[
u(0,t)=u(1,t)=0,\qquad u(x,0)=\sin\pi x,\quad \frac{\partial u}{\partial t}(x,0)=0,
\]
con el método explícito de diferencias finitas,
""" + ONDA + r"""
usando $m=4$ subintervalos en $x$ y $N=4$ pasos hasta $T=1$. Para el primer paso use
""" + PRIMER + r"""
Compare en $t=1$ con la solución exacta $u(x,t)=\cos\pi t\sin\pi x$.
""", BU + "ejercicio 1 del conjunto 12.3, p. 744 (algoritmo 12.4, p. 742; respuesta en p. 859).",
r"""
$h=0.25$, $k=0.25$, $\alpha=1$: $\lambda=1$. Con $\lambda=1$ las fórmulas se simplifican: $w_{i,1}=\frac12\left[f(x_{i+1})+f(x_{i-1})\right]$ y $w_{i,j+1}=w_{i+1,j}+w_{i-1,j}-w_{i,j-1}$. Con $f(x_i)=(0,\allowbreak\ 0.707107,\allowbreak\ 1,\allowbreak\ 0.707107,\allowbreak\ 0)$:
""" + malla_tex(x3, W3, [0, 1, 2, 3, 4]) + r"""
Por ejemplo, $w_{1,1}=\frac12(1+0)=0.5$ y $w_{2,2}=w_{3,1}+w_{1,1}-w_{2,0}=0.5+0.5-1=0$. En $t=1$: $w=(-0.707107,\ -1,\ -0.707107)$, igual a la solución exacta $\cos\pi\sin\pi x_i=-\sin\pi x_i$. Con $\lambda=1$ el método es exacto en los nodos para este problema (véase el análisis de la ecuación 12.26 de Burden).
""")

# 4. Burden 12.3 ej. 2 (a mano)
x4, W4, lam4 = onda(Z, lambda x: np.sin(4 * pi * x), 1 / (4 * pi), 0.5, 4, 0.125, 4)
ex4 = np.sin(0.5) * np.sin(4 * pi * x4)
ej("Burden 12.3 ej. 2",
r"""
Aproxime la solución de
\[
\frac{\partial^2u}{\partial t^2}-\frac1{16\pi^2}\frac{\partial^2u}{\partial x^2}=0,\qquad 0<x<0.5,\ t>0;
\]
\[
u(0,t)=u(0.5,t)=0,\qquad u(x,0)=0,\quad \frac{\partial u}{\partial t}(x,0)=\sin4\pi x,
\]
con el método explícito, $m=4$, $N=4$ y $T=0.5$. Calcule $\lambda$, los valores en cada paso y compare en $t=0.5$ con la solución exacta $u(x,t)=\sin t\sin4\pi x$.
""", BU + "ejercicio 2 del conjunto 12.3, p. 744 (algoritmo 12.4, p. 742).",
r"""
$h=0.5/4=0.125$, $k=0.5/4=0.125$ y $\alpha=1/(4\pi)$, de modo que $\lambda=\alpha k/h=1/(4\pi)=""" + num(lam4, 6) + r"""$ y $\lambda^2=""" + num(lam4 ** 2, 6) + r"""$. Como $f=0$, el primer paso es $w_{i,1}=k\,g(x_i)=0.125\sin4\pi x_i$; después, $w_{i,j+1}=2(1-\lambda^2)w_{i,j}+\lambda^2(w_{i+1,j}+w_{i-1,j})-w_{i,j-1}$:
""" + malla_tex(x4, W4, [0, 1, 2, 3, 4]) + r"""
En $t=0.5$, la solución exacta es $\sin(0.5)\sin4\pi x=(""" + num(ex4[1], 6) + r""",\ 0,\ """ + num(ex4[3], 6) + r""")$; el error en $x=0.125$ es """ + num(abs(W4[4, 1] - ex4[1]), 6) + r""". El error no viene del primer paso ($kg(x_i)=0.125\sin4\pi x_i$ frente a $\sin(0.125)\sin4\pi x_i$, un error de 0.3~\%), sino de la malla espacial: con $h=0.125$ el modo $\sin4\pi x$ tiene solo 4 subintervalos por longitud de onda, y la segunda diferencia lo trata como si su frecuencia fuera $\alpha\sqrt{(4/h^2)\sin^2(2\pi h)}=\alpha\sqrt{128}\approx0.900$ en lugar de $\alpha\cdot4\pi=1$. La solución numérica se parece a $\frac{\sin(0.9t)}{0.9}\sin4\pi x$, que en $t=0.5$ da $0.4834\sin4\pi x$.
""")

# 5. Número CFL
casos5 = [("Sauer, ejemplo 8.6", 2, 0.05, 0.025), ("Sauer, ejemplo 8.6", 2, 0.05, 0.032), ("Sauer, figura 8.11", 6, 0.05, 0.008),
          ("Burden, ejemplo 1", 2, 0.1, 0.05), ("Burden, ej. 3", 1, pi / 20, 0.1), ("Burden, ej. 8", 1 / math.sqrt(0.03), 10, 0.1)]
cfl5 = [c * k / h for _, c, h, k in casos5]
ej("Número CFL",
r"""
Para la ecuación de onda $u_{tt}=c^2u_{xx}$ el método explícito es estable si el número CFL (Courant, Friedrichs y Lewy), $\sigma=ck/h$, cumple $\sigma\le1$. Calcule $\sigma$ y diga si el método es estable:

a) $c=2$, $h=0.05$, $k=0.025$; \quad b) $c=2$, $h=0.05$, $k=0.032$; \quad c) $c=6$, $h=0.05$, $k=0.008$;

d) $c=2$, $h=0.1$, $k=0.05$; \quad e) $c=1$, $h=\pi/20$, $k=0.1$; \quad f) $c=1/\sqrt{LC}$ con $LC=0.03$, $h=10$, $k=0.1$.

g) Interprete la condición $ck\le h$ en términos de la distancia que recorre la onda en un paso de tiempo.
""", SAU + "ejemplo 8.6, teorema 8.5 y figuras 8.10 y 8.11, pp. 395--397, y " + BU + "sección 12.3, p. 744.",
r"""
\[
\begin{array}{ccccc} & c & h & k & \sigma=ck/h\\ \hline
""" + r"\\ ".join(f"{'abcdef'[n]}) & {num(c, 4)} & {num(h, 4) if n != 4 else '\\pi/20'} & {num(k, 3)} & {num(cfl5[n], 4)}" for n, (_, c, h, k) in enumerate(casos5)) + r"""
\end{array}
\]
Son estables todos menos b) ($\sigma=1.28$), que es el caso inestable de la figura 8.10(b) de Sauer. En a) y d) $\sigma=1$ justo en el límite.

g) En un paso de tiempo la onda recorre la distancia $ck$; la condición $ck\le h$ exige que no avance más de un nodo por paso. El valor $w_{i,j+1}$ solo usa los nodos $i-1$, $i$, $i+1$ del paso anterior, así que el dominio de dependencia numérico debe contener al dominio de dependencia de la ecuación, $[x_i-ck,\,x_i+ck]$. Si la onda avanzara más de un nodo por paso, el método no podría "ver" la información que determina la solución.
""")
assert [s <= 1 + 1e-12 for s in cfl5] == [True, False, True, True, True, True]

# ================================================================== INTERMEDIO
# 6. Burden ejemplo 1 y tabla 12.6
x6, W6, lam6 = onda(lambda x: np.sin(pi * x), Z, 2, 1, 10, 0.05, 20)
assert np.allclose(W6[20], np.sin(pi * x6) * np.cos(2 * pi)) and abs(W6[20] - np.sin(pi * x6)).max() < 1e-12
ej("Burden 12.3 ejemplo 1",
r"""
Considere
\[
\frac{\partial^2u}{\partial t^2}-4\frac{\partial^2u}{\partial x^2}=0,\qquad 0<x<1;
\]
\[
u(0,t)=u(1,t)=0,\qquad u(x,0)=\sin\pi x,\quad \frac{\partial u}{\partial t}(x,0)=0,
\]
con $h=0.1$ y $k=0.05$, cuya solución exacta es $u(x,t)=\sin\pi x\cos2\pi t$.

a) Calcule $\lambda$ y los valores $w_{1,1}$, $w_{5,1}$, $w_{1,2}$ y $w_{5,2}$ a mano.

b) Con un programa, avance hasta $t=1$ y compare con la solución exacta.

c) El error de truncamiento del método es $O(h^2+k^2)$, pero los resultados resultan exactos hasta el redondeo. ¿Por qué?
""", BU + "ejemplo 1 y tabla 12.6, p. 743, y ecuación 12.26, pp. 743--744.",
r"""
a) $\alpha=2$: $\lambda=2(0.05)/0.1=1$. Con $\lambda=1$, $w_{i,1}=\frac12\left[f(x_{i+1})+f(x_{i-1})\right]$:
\[
w_{1,1}=\tfrac12(\sin0.2\pi+0)=""" + num(W6[1, 1], 6) + r""",\qquad w_{5,1}=\tfrac12(\sin0.6\pi+\sin0.4\pi)=""" + num(W6[1, 5], 6) + r""",
\]
y $w_{i,2}=w_{i+1,1}+w_{i-1,1}-w_{i,0}$: $w_{1,2}=""" + num(W6[1, 2], 6) + "+0-" + num(W6[0, 1], 6) + "=" + num(W6[2, 1], 6) + r"""$, $w_{5,2}=""" + num(W6[2, 5], 6) + r"""$. Los valores exactos son $\sin\pi x\cos2\pi t$: $u(0.1,\,0.05)=""" + num(np.sin(0.1 * pi) * np.cos(0.1 * pi), 6) + r"""$ y $u(0.5,\,0.1)=""" + num(np.cos(0.2 * pi), 6) + r"""$.

b) En $t=1$ ($N=20$), $w_{i,20}=\sin\pi x_i$ (tabla 12.6 del libro: 0.3090169944, 0.5877852523, \dots, 1), igual a la solución exacta $\sin\pi x\cos2\pi=\sin\pi x$.

c) Con la expansión de Taylor, el error de truncamiento es $\frac1{4!}\left[k^2u_{tttt}-\alpha^2h^2u_{xxxx}\right]+\dots$ Como $u_{tt}=\alpha^2u_{xx}$, se tiene $u_{tttt}=\alpha^4u_{xxxx}$, y el primer término es $\frac{\alpha^2}{4!}\left[\alpha^2k^2-h^2\right]u_{xxxx}$, que es cero si $\lambda=\alpha k/h=1$; lo mismo ocurre con los términos de orden superior. Con $\lambda=1$ el error de truncamiento local es cero; solo quedan los errores del primer paso y de redondeo, y aquí el primer paso también es exacto porque $g=0$ y, con $\lambda=1$, $w_{i,1}=\frac12[f(x_i+h)+f(x_i-h)]$ es la fórmula de d'Alembert.
""")

# 7. Burden 12.3 ej. 5
f7 = lambda x: np.sin(2 * pi * x); g7 = lambda x: 2 * pi * np.sin(2 * pi * x)
x7, W7, lam7 = onda(f7, g7, 1, 1, 10, 0.1, 3)
u7 = lambda x, t: np.sin(2 * pi * x) * (np.cos(2 * pi * t) + np.sin(2 * pi * t))
cerca(W7[3, 2], 0.6729902, 6e-8); cerca(u7(0.2, 0.3), 0.61061587, 6e-9)
ej("Burden 12.3 ej. 5",
r"""
Aproxime la solución de
\[
\frac{\partial^2u}{\partial t^2}-\frac{\partial^2u}{\partial x^2}=0,\qquad 0<x<1;
\]
\[
u(0,t)=u(1,t)=0,\qquad u(x,0)=\sin2\pi x,\quad \frac{\partial u}{\partial t}(x,0)=2\pi\sin2\pi x,
\]
con el método explícito, $h=0.1$ y $k=0.1$, hasta $t=0.3$, y compare con la solución exacta $u(x,t)=\sin2\pi x\,(\cos2\pi t+\sin2\pi t)$.

a) Calcule el primer paso en $x=0.2$ y $x=0.5$.

b) Complete el cálculo hasta $t=0.3$ (puede usar un programa) y explique de dónde viene el error, si $\lambda=1$.
""", BU + "ejercicio 5 del conjunto 12.3, p. 745 (respuesta en p. 859).",
r"""
a) $\lambda=1$: $w_{i,1}=\frac12\left[f(x_{i+1})+f(x_{i-1})\right]+k\,g(x_i)$. En $x=0.2$: $\frac12(\sin0.6\pi+\sin0.2\pi)+0.1(2\pi)\sin0.4\pi=""" + num(W7[1, 2], 6) + r"""$ (exacto: """ + num(u7(0.2, 0.1), 6) + r"""). En $x=0.5$: $w_{5,1}=""" + num(W7[1, 5], 6) + r"""$ (exacto 0, porque $\sin\pi=0$).

b)""" + tabla([("x", [0.2, 0.5, 0.8]), ("w(x,0.3)", [W7[3, 2], W7[3, 5], W7[3, 8]]), ("u(x,0.3)", [u7(0.2, .3), u7(0.5, .3), u7(0.8, .3)])], d=7) + r"""
Coincide con el libro (0.6729902 frente a 0.61061587). Con $\lambda=1$ la ecuación en diferencias no introduce error de truncamiento, así que todo el error viene del primer paso: el término $kg(x_i)$ aproxima la parte de la solución debida a la velocidad inicial, $\frac1{2\pi}\sin2\pi x\,\sin2\pi t\cdot2\pi$, con $\sin(2\pi k)\approx2\pi k$, y $\sin(0.2\pi)=0.5878$ frente a $0.2\pi=0.6283$. Ese error de un 7~\% se arrastra en los pasos siguientes. Un $k$ menor, o una fórmula de primer paso más exacta para el término de $g$, lo reduce.
""")

# 8. Burden 12.3 ej. 3: tres mallas
libro8 = {(10, 0.05): [0.5163933, 0.8785407], (20, 0.1): [0.5159163, 0.8777292], (20, 0.05): [0.5159602, 0.8778039]}
R8 = {}
for (m, k), v in libro8.items():
    x, W, lam = onda(np.sin, Z, 1, pi, m, k, round(0.5 / k)); R8[(m, k)] = (x, W, lam)
    assert np.allclose([W[-1, m // 5], W[-1, m // 2]], v, atol=6e-8)
ex8 = [np.cos(0.5) * np.sin(pi / 5), np.cos(0.5)]
ej("Burden 12.3 ej. 3",
r"""
Aproxime la solución de
\[
\frac{\partial^2u}{\partial t^2}-\frac{\partial^2u}{\partial x^2}=0,\qquad 0<x<\pi;
\]
\[
u(0,t)=u(\pi,t)=0,\qquad u(x,0)=\sin x,\quad \frac{\partial u}{\partial t}(x,0)=0,
\]
con el método explícito y (i) $h=\pi/10$, $k=0.05$; (ii) $h=\pi/20$, $k=0.1$; (iii) $h=\pi/20$, $k=0.05$. Compare en $t=0.5$, en $x=\pi/5$ y $x=\pi/2$, con la solución exacta $u(x,t)=\cos t\sin x$.

a) Calcule $\lambda$ en cada caso.

b) Obtenga los resultados con un programa y analice cómo influyen $h$ y $k$ en el error.
""", BU + "ejercicio 3 del conjunto 12.3, p. 744 (respuesta en p. 859).",
r"""
""" + tabla([(r"\text{malla}", [r"h=\pi/10,\ k=0.05", r"h=\pi/20,\ k=0.1", r"h=\pi/20,\ k=0.05"]),
             (r"\lambda", [R8[c][2] for c in libro8]), (r"w(\pi/5,\,0.5)", [R8[c][1][-1, c[0] // 5] for c in libro8]),
             (r"w(\pi/2,\,0.5)", [R8[c][1][-1, c[0] // 2] for c in libro8]),
             (r"|E|\ \text{en}\ \pi/2", [sig(abs(R8[c][1][-1, c[0] // 2] - ex8[1]), 3) for c in libro8])], d=7) + r"""
La solución exacta es $u(\pi/5,\,0.5)=""" + num(ex8[0], 7) + r"""$ y $u(\pi/2,\,0.5)=""" + num(ex8[1], 7) + r"""$. Los resultados coinciden con los del libro. Al pasar de $h=\pi/10$ a $h=\pi/20$ (con $k=0.05$) el error baja a cerca de la cuarta parte: domina el error espacial $O(h^2)$. Con $h=\pi/20$, pasar de $k=0.1$ a $k=0.05$ apenas cambia el error, porque con $\lambda=0.64$ y $\lambda=0.32$ el error temporal ya es pequeño frente al espacial. Los tres casos cumplen $\lambda\le1$.
""")

# 9. Burden 12.3 ej. 4: primer paso simple
R9 = {c: onda(np.sin, Z, 1, pi, c[0], c[1], round(0.5 / c[1]), primer="simple") for c in libro8}
e9 = {c: abs(R9[c][1][-1, c[0] // 2] - ex8[1]) for c in libro8}
e8 = {c: abs(R8[c][1][-1, c[0] // 2] - ex8[1]) for c in libro8}
assert all(e9[c] > 5 * e8[c] for c in libro8)
ej("Burden 12.3 ej. 4",
r"""
Repita el problema $u_{tt}=u_{xx}$, $0<x<\pi$, $u(0,t)=u(\pi,t)=0$, $u(x,0)=\sin x$, $u_t(x,0)=0$, con las mismas tres mallas [(i) $h=\pi/10$, $k=0.05$; (ii) $h=\pi/20$, $k=0.1$; (iii) $h=\pi/20$, $k=0.05$], pero usando para el primer paso la aproximación
\[
w_{i,1}=w_{i,0}+k\,g(x_i).
\]
a) ¿De qué orden es el error de esta aproximación? ¿Y el de la fórmula 12.25 de Burden?

b) Compare los errores en $(\pi/2,\,0.5)$ con los obtenidos con la fórmula 12.25 ($w(\pi/2,0.5)=0.8785407$, $0.8777292$ y $0.8778039$; exacto $0.8775826$).
""", BU + "ejercicio 4 del conjunto 12.3, p. 745 (ecuaciones 12.24 y 12.25, pp. 741--742).",
r"""
a) La fórmula $w_{i,1}=w_{i,0}+kg(x_i)$ sale de una diferencia hacia adelante para $u_t(x,0)$: su error es $\frac{k^2}2u_{tt}$, de orden $O(k^2)$ en el primer paso, que se propaga como un error $O(k)$ global, por debajo del $O(h^2+k^2)$ del resto del método. La fórmula 12.25 agrega el término $\frac{\alpha^2k^2}2f''(x_i)$, aproximado con diferencias centradas, y su error es $O(k^3+h^2k^2)$.

b)""" + tabla([(r"\text{malla}", ["(i)", "(ii)", "(iii)"]), (r"w(\pi/2,0.5)\ \text{simple}", [R9[c][1][-1, c[0] // 2] for c in libro8]),
                 (r"|E|\ \text{simple}", [sig(e9[c], 3) for c in libro8]), (r"|E|\ \text{ec. 12.25}", [sig(e8[c], 3) for c in libro8])], d=7) + r"""
Con el primer paso simple los errores son varias veces mayores y dependen sobre todo de $k$: con $k=0.1$ el error es casi el doble que con $k=0.05$. Aquí $g=0$, así que la fórmula simple deja $w_{i,1}=w_{i,0}$, como si la cuerda no se moviera durante el primer paso, cuando en realidad ya empieza a acelerar ($u_{tt}=f''=-\sin x$).
""")

# ================================================================== AVANZADO
# 10. Sauer teorema 8.5 y ej. 5 y 6
def A_onda(s, n):
    return (2 - 2 * s ** 2) * np.eye(n) + s ** 2 * (np.eye(n, k=1) + np.eye(n, k=-1))
def rho_onda(s, n):
    A = A_onda(s, n); Ap = np.block([[A, -np.eye(n)], [np.eye(n), np.zeros((n, n))]])
    return max(abs(np.linalg.eigvals(Ap)))
rho10 = {s: rho_onda(s, 19) for s in (0.5, 0.96, 1.28)}
assert rho10[0.5] < 1 + 1e-9 and rho10[0.96] < 1 + 1e-9 and rho10[1.28] > 1.5
mu10 = np.linalg.eigvalsh(A_onda(1.28, 19))
ej("Sauer teorema 8.5 (estabilidad)",
r"""
El método explícito para $u_{tt}=c^2u_{xx}$ con extremos fijos se escribe $\mathbf w_{j+1}=A\mathbf w_j-\mathbf w_{j-1}+\sigma^2\mathbf s_j$, donde $\sigma=ck/h$ y $A$ es tridiagonal con $2-2\sigma^2$ en la diagonal y $\sigma^2$ en las dos diagonales vecinas.

a) Escriba el método como una recursión de un paso, $\begin{bmatrix}\mathbf w_{j+1}\\ \mathbf w_j\end{bmatrix}=A'\begin{bmatrix}\mathbf w_j\\ \mathbf w_{j-1}\end{bmatrix}+\dots$, y diga qué condición sobre $A'$ asegura la estabilidad.

b) Demuestre que los valores propios de $A$ están entre $2-4\sigma^2$ y $2$.

c) Si $\lambda$ es valor propio de $A'$, demuestre que $\mu=\lambda+1/\lambda$ es valor propio de $A$. Use que, si $\lambda+1/\lambda$ es real con $|\lambda+1/\lambda|\le2$, entonces $|\lambda|=1$, para concluir que el método es estable si $\sigma\le1$.

d) Compruebe con NumPy el radio espectral de $A'$ para $m=20$ ($19$ nodos interiores) y $\sigma=0.5$, $0.96$ y $1.28$.
""", SAU + "teorema 8.5 y su demostración, pp. 395--396, y ejercicios 5 y 6 de la sección 8.2, p. 397.",
r"""
a) $A'=\begin{bmatrix}A&-I\\ I&0\end{bmatrix}$. El error se propaga como $\mathbf e_{j+1}'=A'\mathbf e_j'$; no se amplifica si todos los valores propios de $A'$ tienen módulo menor o igual que 1.

b) $A=2I-\sigma^2T$, con $T=\operatorname{tridiag}(-1,2,-1)$, cuyos valores propios son $4\sin^2\frac{i\pi}{2m}\in(0,4)$. Luego los de $A$ son $2-4\sigma^2\sin^2\frac{i\pi}{2m}$, entre $2-4\sigma^2$ y $2$.

c) Si $A'\begin{bmatrix}\mathbf y\\ \mathbf z\end{bmatrix}=\lambda\begin{bmatrix}\mathbf y\\ \mathbf z\end{bmatrix}$, entonces $A\mathbf y-\mathbf z=\lambda\mathbf y$ y $\mathbf y=\lambda\mathbf z$; sustituyendo $\mathbf z=\mathbf y/\lambda$: $A\mathbf y=(\lambda+1/\lambda)\mathbf y$. Si $\sigma\le1$, los valores propios $\mu$ de $A$ están en $[2-4\sigma^2,\,2]\subset[-2,\,2]$, así que $\lambda+1/\lambda=\mu$ es real con $|\mu|\le2$, y por el resultado citado $|\lambda|=1$: el error no crece. Si $\sigma>1$, algún $\mu<-2$ y la ecuación $\lambda^2-\mu\lambda+1=0$ tiene una raíz real con $|\lambda|>1$.

d)""" + tabla([(r"\sigma", [0.5, 0.96, 1.28]), (r"\rho(A')", [rho10[s] for s in (0.5, 0.96, 1.28)])], d=4) + r"""
Para $\sigma=1.28$ el menor valor propio de $A$ es $""" + num(mu10.min(), 4) + r"""<-2$, y el factor de crecimiento por paso es $""" + num(rho10[1.28], 4) + r"""$: es la inestabilidad de la figura 8.10(b) de Sauer.
""")

# 11. λ = 1 frente a λ = 1/2
x11, W11a, _ = onda(lambda x: np.sin(pi * x), Z, 2, 1, 10, 0.05, 20)
x11, W11b, _ = onda(lambda x: np.sin(pi * x), Z, 2, 1, 10, 0.025, 40)
x11c, W11c, _ = onda(lambda x: np.sin(pi * x), Z, 2, 1, 20, 0.025, 40)
ex11 = np.sin(pi * x11)
e11 = [abs(W11a[-1] - ex11).max(), abs(W11b[-1] - ex11).max()]
ex11c = np.sin(pi * 0.05 * np.arange(21)); e11c = abs(W11c[-1] - ex11c).max()
assert e11[0] < 1e-15 and e11c < 1e-15 and e11[1] > 1e-5
ej("Burden 12.3 error de truncamiento",
r"""
Para el problema $u_{tt}=4u_{xx}$, $0<x<1$, $u(0,t)=u(1,t)=0$, $u(x,0)=\sin\pi x$, $u_t(x,0)=0$ (solución exacta $u=\sin\pi x\cos2\pi t$):

a) A partir de las expansiones de Taylor, escriba el error de truncamiento local del método explícito y demuestre que se anula si $\lambda=\alpha k/h=1$.

b) Con un programa, calcule el error máximo en $t=1$ con (i) $h=0.1$, $k=0.05$; (ii) $h=0.1$, $k=0.025$; (iii) $h=0.05$, $k=0.025$. ¿Disminuir $k$ siempre mejora el resultado?
""", BU + "ecuación 12.26 y análisis del ejemplo 1, pp. 743--744.",
r"""
a) Al sustituir la solución exacta en la ecuación en diferencias:
\[
\tau_{ij}=\frac{2}{4!}\left[k^2\frac{\partial^4u}{\partial t^4}-\alpha^2h^2\frac{\partial^4u}{\partial x^4}\right]+\frac{2}{6!}\left[k^4\frac{\partial^6u}{\partial t^6}-\alpha^2h^4\frac{\partial^6u}{\partial x^6}\right]+\cdots
\]
(dividido entre $k^2$ y $h^2$ según el término). De la ecuación, $\partial_t^4u=\alpha^4\partial_x^4u$ y $\partial_t^6u=\alpha^6\partial_x^6u$, así que el primer corchete es $\alpha^2(\alpha^2k^2-h^2)\,\partial_x^4u$ y el segundo $\alpha^2(\alpha^4k^4-h^4)\,\partial_x^6u$: todos se anulan si $\alpha k=h$.

b)""" + tabla([(r"\text{malla}", [r"h=0.1,\ k=0.05", r"h=0.1,\ k=0.025", r"h=0.05,\ k=0.025"]), (r"\lambda", [1, 0.5, 1]),
                (r"\max|E|", [r"<10^{-15}", sig(e11[1], 3), r"<10^{-15}"])]) + r"""
No: con $h=0.1$, reducir $k$ a la mitad ($\lambda=0.5$) empeora el resultado, porque se pierde la cancelación exacta de los errores de $t$ y $x$ y aparece el error $O(h^2)$. Para la ecuación de onda con coeficiente constante, lo mejor es trabajar con $\lambda$ igual o cercano a 1 (en el límite de estabilidad).
""")

# 12. Burden 12.3 ej. 6: dato inicial discontinuo
f12 = lambda x: np.where(x <= 0.5 + 1e-12, 1.0, -1.0)
x12, W12, _ = onda(f12, Z, 1, 1, 10, 0.1, 10)
Fn12 = W12[0].copy()                              # datos en los nodos (extremos en 0)
def F12(n):                                        # extensión impar y 2-periódica, en índices
    n = np.mod(n + 10, 20) - 10
    return np.where(n < 0, -Fn12[np.abs(n)], Fn12[np.minimum(np.abs(n), 10)])
i12 = np.arange(1, 10)
for j in range(1, 11):
    assert np.allclose(W12[j, 1:-1], (F12(i12 - j) + F12(i12 + j)) / 2), j
x12b, W12b, _ = onda(f12, Z, 1, 1, 10, 0.05, 6)
ej("Burden 12.3 ej. 6",
r"""
Aproxime la solución de
\[
\frac{\partial^2u}{\partial t^2}-\frac{\partial^2u}{\partial x^2}=0,\qquad 0<x<1;
\]
\[
u(0,t)=u(1,t)=0,\qquad u(x,0)=\begin{cases}1,&0\le x\le\frac12\\ -1,&\frac12<x\le1\end{cases},\quad \frac{\partial u}{\partial t}(x,0)=0,
\]
con el método explícito y $h=k=0.1$.

a) Calcule a mano los dos primeros pasos.

b) Con un programa avance hasta $t=1$. Compare con la solución de d'Alembert, $u(x,t)=\frac12\left[F(x-t)+F(x+t)\right]$, donde $F$ es la extensión impar y 2-periódica del dato inicial (evaluada en los nodos con los mismos valores de $f$).

c) Repita con $k=0.05$ ($\lambda=0.5$) hasta $t=0.3$. ¿Qué ocurre con el salto?
""", BU + "ejercicio 6 del conjunto 12.3, p. 745.",
r"""
a) $\lambda=1$; los nodos interiores son $x=0.1,\dots,0.9$, con $f=(1,\allowbreak1,\allowbreak1,\allowbreak1,\allowbreak1,\allowbreak-1,\allowbreak-1,\allowbreak-1,\allowbreak-1)$ (en $x=0.5$, $f=1$) y extremos en 0.
\[
w_{\cdot,1}=""" + vec_t(W12[1, 1:-1], 1) + r""",\qquad w_{\cdot,2}=""" + vec_t(W12[2, 1:-1], 1) + r""".
\]
Por ejemplo, $w_{1,1}=\frac12(f_2+f_0)=\frac12(1+0)=0.5$: el extremo fijo en cero empieza a "tirar" de la cuerda.

b) Con $\lambda=1$ el esquema reproduce exactamente en los nodos la solución de d'Alembert de los datos discretos, en todos los pasos (lo comprobó el programa): el salto viaja sin deformarse, un nodo por paso, en ambas direcciones, y se refleja con signo cambiado en los extremos fijos. En $t=1$: $w=""" + vec_t(W12[10, 1:-1], 1) + r"""$, la imagen invertida del dato inicial.

c) Con $\lambda=0.5$ ya no hay cancelación exacta: en $t=0.3$, $w=""" + vec_t(W12b[6, 1:-1], 3) + r"""$. El salto se suaviza y aparecen oscilaciones (dispersión numérica): los modos de alta frecuencia que forman la discontinuidad viajan a velocidades distintas en la malla. Con datos discontinuos, la elección $\lambda=1$ es la única que conserva el salto nítido.
""")

# 13. Análisis de von Neumann y crecimiento con σ = 1.28
z13 = lambda s: max(abs(np.roots([1, -(2 - 4 * s ** 2), 1])))
g13 = z13(1.28); n13 = math.log(1e16) / math.log(g13)
ej("Sauer ejemplo 8.6 (crecimiento del error)",
r"""
Para el método explícito de la ecuación de onda, un error de la forma $e_{i,j}=z^j e^{\mathrm i\,i\theta}$ (con $\mathrm i^2=-1$ y $\theta$ el número de onda de la malla) satisface la misma ecuación en diferencias.

a) Deduzca la ecuación característica $z^2-\left(2-4\sigma^2\sin^2\frac\theta2\right)z+1=0$, con $\sigma=ck/h$.

b) Demuestre que $|z|\le1$ para todo $\theta$ si y solo si $\sigma\le1$.

c) Para $\sigma=1.28$ (el caso inestable del ejemplo 8.6 de Sauer, $c=2$, $h=0.05$, $k=0.032$), calcule el factor de crecimiento del modo más oscilante ($\theta=\pi$) y estime cuántos pasos se necesitan para que un error de redondeo de $10^{-16}$ alcance un tamaño de orden 1. ¿A qué tiempo corresponde?
""", SAU + "ejemplo 8.6 y figura 8.10, p. 395 (teorema 8.5, p. 395).",
r"""
a) Al sustituir en $e_{i,j+1}=2(1-\sigma^2)e_{i,j}+\sigma^2(e_{i+1,j}+e_{i-1,j})-e_{i,j-1}$ y dividir entre $z^{j-1}e^{\mathrm i\,i\theta}$:
\[
z^2=\left[2(1-\sigma^2)+2\sigma^2\cos\theta\right]z-1=\left(2-4\sigma^2\sin^2\tfrac\theta2\right)z-1 .
\]
b) El producto de las raíces es 1. Si $b=2-4\sigma^2\sin^2\frac\theta2$ cumple $|b|\le2$, las raíces son complejas conjugadas (o dobles) de módulo 1. Si $b<-2$, son reales y una tiene módulo mayor que 1. Como $\sin^2\frac\theta2$ llega a 1, $|b|\le2$ para todo $\theta$ exige $4\sigma^2\le4$, es decir, $\sigma\le1$.

c) Con $\theta=\pi$, $b=2-4(1.28)^2=""" + num(2 - 4 * 1.28 ** 2, 4) + r"""$ y la raíz mayor en valor absoluto es $|z|=""" + num(g13, 4) + r"""$. Para crecer de $10^{-16}$ a 1 se necesitan $n=\ln10^{16}/\ln""" + num(g13, 4) + r"""\approx""" + num(n13, 0) + r"""$ pasos, es decir, $t\approx""" + num(n13 * 0.032, 2) + r"""$. Por eso en la figura 8.10(b) la solución empieza bien y se destruye antes de $t=1$.
""")

# ================================================================== CÓDIGO
# 14. Algoritmo 12.4 de Burden
out14 = programa("U7-onda-burden.py", r'''
# Método explícito para la ecuación de onda (Burden, algoritmo 12.4)
#   u_tt - alpha^2 u_xx = 0, 0 < x < l;  u(0,t) = u(l,t) = 0
#   u(x,0) = f(x),  u_t(x,0) = g(x)
import numpy as np


def onda(f, g, alpha, l, T, m, N):
    h = l / m
    k = T / N
    lam = alpha * k / h
    if lam > 1:
        print(f"Advertencia: lambda = {lam:.4f} > 1, el método es inestable")
    x = np.linspace(0, l, m + 1)
    w = np.zeros((N + 1, m + 1))           # w[j, i] aproxima u(x_i, t_j)
    w[0, 1:-1] = f(x[1:-1])
    # primer paso, ecuación (12.25)
    w[1, 1:-1] = ((1 - lam**2) * f(x[1:-1])
                  + lam**2 / 2 * (f(x[2:]) + f(x[:-2])) + k * g(x[1:-1]))
    for j in range(1, N):                 # ecuación (12.19)
        w[j + 1, 1:-1] = (2 * (1 - lam**2) * w[j, 1:-1]
                          + lam**2 * (w[j, 2:] + w[j, :-2]) - w[j - 1, 1:-1])
    return x, w, lam


pi = np.pi
cero = lambda x: 0 * x
casos = [
    ("Ejemplo 1", lambda x: np.sin(pi * x), cero, 2, 1, 1, 10, 20,
     lambda x, t: np.sin(pi * x) * np.cos(2 * pi * t)),
    ("Ejercicio 1", lambda x: np.sin(pi * x), cero, 1, 1, 1, 4, 4,
     lambda x, t: np.cos(pi * t) * np.sin(pi * x)),
    ("Ejercicio 2", cero, lambda x: np.sin(4 * pi * x), 1 / (4 * pi), 0.5, 0.5,
     4, 4, lambda x, t: np.sin(t) * np.sin(4 * pi * x)),
]
for nombre, f, g, alpha, l, T, m, N, u in casos:
    x, w, lam = onda(f, g, alpha, l, T, m, N)
    err = np.abs(w[-1] - u(x, T)).max()
    print(f"{nombre}: lambda = {lam:.4f}, t = {T}, error máximo = {err:.2e}")
    print("   w =", np.round(w[-1], 7))
''')
assert "error máximo = 1.11e-16" in out14 or "Ejemplo 1: lambda = 1.0000" in out14
ej("Burden algoritmo 12.4",
r"""
Escriba en Python el algoritmo 12.4 de Burden y Faires (método explícito para $u_{tt}-\alpha^2u_{xx}=0$ con extremos fijos en cero), con el primer paso
""" + PRIMER + r"""
y los siguientes con
""" + ONDA + r"""
El programa debe advertir si $\lambda>1$. Pruébelo con:

a) el ejemplo 1 ($\alpha=2$, $u(x,0)=\sin\pi x$, $u_t(x,0)=0$, $h=0.1$, $k=0.05$, hasta $t=1$; solución exacta $\sin\pi x\cos2\pi t$);

b) el ejercicio 1 ($\alpha=1$, $u(x,0)=\sin\pi x$, $u_t=0$, $m=N=4$, $T=1$);

c) el ejercicio 2 ($\alpha=1/(4\pi)$, $l=0.5$, $u(x,0)=0$, $u_t(x,0)=\sin4\pi x$, $m=N=4$, $T=0.5$; exacta $\sin t\sin4\pi x$).
""", BU + "algoritmo 12.4, p. 742, ejemplo 1, p. 743, y ejercicios 1 y 2 del conjunto 12.3, p. 744.",
codigo("U7-onda-burden.py") + salida("U7-onda-burden.py") + r"""
En a) y b) $\lambda=1$ y el método es exacto hasta el redondeo (la tabla 12.6 del libro muestra lo mismo). En c) $\lambda=0.0796$ y el error, de unos $5\times10^{-3}$, se debe a la malla gruesa en $x$: con $h=0.125$ la frecuencia del modo $\sin4\pi x$ en la malla es 0.900 en lugar de 1. La matriz \texttt{w[j, i]} guarda todos los niveles de tiempo porque cada paso necesita los dos anteriores.
""")

# 15. Sauer problemas de computadora 1 (fronteras no nulas)
out15 = programa("U7-onda-sauer.py", r'''
# Ecuación de onda u_tt = c^2 u_xx con fronteras no nulas
# (Sauer, sección 8.2, problema de computadora 1; ejercicio 1)
import numpy as np


def onda(c, f, g, izq, der, a, b, T, h, k):
    """Método explícito (Sauer, ecs. 8.30 y 8.32) en [a, b] x [0, T]."""
    m = round((b - a) / h)
    N = round(T / k)
    s = c * k / h                              # número CFL
    x = np.linspace(a, b, m + 1)
    w = np.zeros((N + 1, m + 1))
    w[0] = f(x)
    w[:, 0] = izq(k * np.arange(N + 1))        # u(a, t)
    w[:, -1] = der(k * np.arange(N + 1))       # u(b, t)
    w[0, 0], w[0, -1] = izq(0), der(0)
    w[1, 1:-1] = ((1 - s**2) * w[0, 1:-1] + k * g(x[1:-1])
                  + s**2 / 2 * (w[0, :-2] + w[0, 2:]))
    for j in range(1, N):
        w[j + 1, 1:-1] = ((2 - 2 * s**2) * w[j, 1:-1]
                          + s**2 * (w[j, :-2] + w[j, 2:]) - w[j - 1, 1:-1])
    return x, w, s


pi = np.pi
problemas = {
    "(a)": (4, lambda x: np.sin(pi * x), lambda x: 0 * x,
            lambda t: 0 * t, lambda t: 0 * t,
            lambda x, t: np.sin(pi * x) * np.cos(4 * pi * t)),
    "(b)": (2, lambda x: np.exp(-x), lambda x: -2 * np.exp(-x),
            lambda t: np.exp(-2 * t), lambda t: np.exp(-1 - 2 * t),
            lambda x, t: np.exp(-x - 2 * t)),
    "(c)": (1, lambda x: np.log(1 + x), lambda x: 1 / (1 + x),
            lambda t: np.log(1 + t), lambda t: np.log(2 + t),
            lambda x, t: np.log(1 + x + t)),
}
h = 0.05
for nombre, (c, f, g, izq, der, u) in problemas.items():
    x, w, s = onda(c, f, g, izq, der, 0, 1, 1, h, h / c)
    t = np.linspace(0, 1, w.shape[0])
    err = np.abs(w - u(x[None, :], t[:, None])).max()
    print(f"{nombre} c = {c}, k = {h / c:.4f}, CFL = {s:.2f}: "
          f"error máximo en la malla = {err:.2e}")
''')
ej("Sauer 8.2 problema de computadora 1",
r"""
Escriba un programa para el método explícito de la ecuación de onda $u_{tt}=c^2u_{xx}$ en $[a,b]\times[0,T]$ que admita fronteras no nulas, $u(a,t)=l(t)$ y $u(b,t)=r(t)$, con el primer paso
\[
w_{i,1}=(1-\sigma^2)w_{i,0}+kg(x_i)+\frac{\sigma^2}2\left(w_{i-1,0}+w_{i+1,0}\right),\qquad \sigma=\frac{ck}h .
\]
Resuelva los tres problemas del ejercicio 1 de la sección 8.2 de Sauer en $0\le x\le1$, $0\le t\le1$ con $h=0.05$ y $k=h/c$, y calcule el error máximo en toda la malla:

(a) $u_{tt}=16u_{xx}$, $u(x,0)=\sin\pi x$, $u_t(x,0)=0$, $u(0,t)=u(1,t)=0$ (exacta $\sin\pi x\cos4\pi t$);

(b) $u_{tt}=4u_{xx}$, $u(x,0)=e^{-x}$, $u_t(x,0)=-2e^{-x}$, $u(0,t)=e^{-2t}$, $u(1,t)=e^{-1-2t}$ (exacta $e^{-x-2t}$);

(c) $u_{tt}=u_{xx}$, $u(x,0)=\ln(1+x)$, $u_t(x,0)=1/(1+x)$, $u(0,t)=\ln(1+t)$, $u(1,t)=\ln(2+t)$ (exacta $\ln(1+x+t)$).
""", SAU + "problema de computadora 1 de la sección 8.2, p. 397 (ecuaciones 8.30 y 8.32, pp. 393--394; ejercicio 1, p. 396). En lugar de la gráfica con \\texttt{mesh} se pide el error.",
codigo("U7-onda-sauer.py") + salida("U7-onda-sauer.py") + r"""
Con $k=h/c$ el número CFL es exactamente 1, de modo que la ecuación en diferencias no tiene error de truncamiento y solo cuenta el primer paso. En (a) el primer paso también es exacto, porque $g=0$ y la fórmula se reduce a $\frac12(w_{i-1,0}+w_{i+1,0})$, la de d'Alembert. En (b) y (c) el término $kg(x_i)$ aproxima $\int g$ sobre el intervalo $[x_i-ck,\,x_i+ck]$ por el punto medio y deja un pequeño error que se arrastra a toda la malla. Las fronteras se imponen copiando $l(t_j)$ y $r(t_j)$ en la primera y la última columna antes de avanzar.
""")

# 16. Sauer problemas de computadora 3 y 4: tabla de convergencia
out16 = programa("U7-onda-convergencia.py", r'''
# Convergencia del método explícito para la ecuación de onda
# (Sauer, sección 8.2, problemas de computadora 3 y 4)
import numpy as np


def onda(c, f, g, izq, der, h, k, T=1.0):
    m = round(1 / h); N = round(T / k); s = c * k / h
    x = np.linspace(0, 1, m + 1); t = k * np.arange(N + 1)
    w = np.zeros((N + 1, m + 1))
    w[0] = f(x); w[:, 0] = izq(t); w[:, -1] = der(t)
    w[1, 1:-1] = ((1 - s**2) * w[0, 1:-1] + k * g(x[1:-1])
                  + s**2 / 2 * (w[0, :-2] + w[0, 2:]))
    for j in range(1, N):
        w[j + 1, 1:-1] = ((2 - 2 * s**2) * w[j, 1:-1]
                          + s**2 * (w[j, :-2] + w[j, 2:]) - w[j - 1, 1:-1])
    return w


pi = np.pi
# Ejercicio 2 de Sauer (c = 2): u_tt = 4 u_xx
prob = {
    "(a)": (lambda x: 0 * x, lambda x: 2 * pi * np.sin(pi * x),
            lambda t: 0 * t, lambda t: 0 * t,
            lambda x, t: np.sin(pi * x) * np.sin(2 * pi * t)),
    "(b)": (lambda x: x**5, lambda x: 10 * x**4,
            lambda t: 32 * t**5, lambda t: (1 + 2 * t)**5,
            lambda x, t: (x + 2 * t)**5),
    "(c)": (np.sinh, lambda x: 0 * x, lambda t: 0 * t,
            lambda t: 0.5 * (np.e - 1 / np.e) * np.cosh(2 * t),
            lambda x, t: np.sinh(x) * np.cosh(2 * t)),
}
c = 2
for nombre, (f, g, izq, der, u) in prob.items():
    print(f"Ejercicio 2{nombre}: aproximación y error en (1/4, 3/4)")
    print("   h       k        w(1/4,3/4)        error     cociente")
    anterior = None
    for p in range(4, 9):
        for kfac in (1.0, 0.5):                 # CFL = 1 y CFL = 0.5
            h = 2.0**-p; k = kfac * h / c
            w = onda(c, f, g, izq, der, h, k)
            i = round(0.25 / h); j = round(0.75 / k)
            e = abs(w[j, i] - u(0.25, 0.75))
            if kfac == 0.5:
                coc = f"{anterior / e:8.2f}" if anterior else ""
                anterior = e
                print(f" 2^-{p}  h/(2c)  {w[j, i]:16.10f}  {e:10.2e} {coc}")
''')
ej("Sauer 8.2 problemas de computadora 3 y 4",
r"""
Para los problemas del ejercicio 2 de la sección 8.2 de Sauer, con $u_{tt}=4u_{xx}$ en $0\le x\le1$, $0\le t\le1$:

(a) $u(x,0)=0$, $u_t(x,0)=2\pi\sin\pi x$, $u(0,t)=u(1,t)=0$ (exacta $\sin\pi x\sin2\pi t$);

(b) $u(x,0)=x^5$, $u_t(x,0)=10x^4$, $u(0,t)=32t^5$, $u(1,t)=(1+2t)^5$ (exacta $(x+2t)^5$);

(c) $u(x,0)=\sinh x$, $u_t(x,0)=0$, $u(0,t)=0$, $u(1,t)=\frac12(e-e^{-1})\cosh2t$ (exacta $\sinh x\cosh2t$),

escriba un programa que haga una tabla de la aproximación y del error en $(x,t)=(1/4,\,3/4)$ para $h=2^{-p}$, $p=4,\dots,8$. Use $k=h/(2c)$ (número CFL igual a $\frac12$) y calcule el cociente entre errores sucesivos. ¿Qué orden de convergencia se observa?
""", SAU + "problemas de computadora 3 y 4 de la sección 8.2, p. 398 (ejercicio 2, p. 397). El libro pide $h=ck$ (CFL igual a 1); aquí se usa CFL $=\\frac12$, porque con CFL $=1$ el error depende casi solo del primer paso.",
codigo("U7-onda-convergencia.py") + salida("U7-onda-convergencia.py") + r"""
Los cocientes se acercan a 4: al dividir $h$ (y $k$) entre 2 el error baja a la cuarta parte, como corresponde a un método $O(h^2)+O(k^2)$. En el problema (b), la solución es un polinomio de grado 5 y sus derivadas cuartas son grandes, por eso los errores absolutos son mayores. En el enunciado del libro, la condición del problema (b) aparece como $u(1,t)=(1+2t)^5$ seguida de una letra «f» sobrante.
""")

# 17. Sauer ejemplo 8.6: experimento de estabilidad
out17 = programa("U7-onda-cfl.py", r'''
# Estabilidad del método explícito para la ecuación de onda: condición CFL
# (Sauer, ejemplo 8.6 y figuras 8.10 y 8.11)
import numpy as np


def onda(c, h, k, T):
    """u_tt = c^2 u_xx, u(x,0) = sin(pi x), u_t = 0, extremos en cero."""
    m = round(1 / h); N = round(T / k); s = c * k / h
    x = np.linspace(0, 1, m + 1)
    w_ant = np.sin(np.pi * x)
    w = w_ant.copy()
    w[1:-1] = (1 - s**2) * w_ant[1:-1] + s**2 / 2 * (w_ant[:-2] + w_ant[2:])
    maximos = []
    for j in range(1, N):
        w_sig = np.zeros_like(w)
        w_sig[1:-1] = ((2 - 2 * s**2) * w[1:-1]
                       + s**2 * (w[:-2] + w[2:]) - w_ant[1:-1])
        w_ant, w = w, w_sig
        maximos.append(np.abs(w).max())
    return s, maximos


for c, k in [(2, 0.025), (2, 0.032), (6, 0.008)]:
    s, maximos = onda(c, 0.05, k, 1.0)
    print(f"c = {c}, h = 0.05, k = {k}: CFL = {s:.2f}")
    for n in (5, 10, 20, len(maximos)):
        n = min(n, len(maximos))
        print(f"   paso {n + 1:3d} (t = {(n + 1) * k:.3f}): max|w| = "
              f"{maximos[n - 1]:.3e}")
''')
m17 = re.search(r"CFL = 1.28\n(?:.*\n){3}.*max\|w\| = ([\d.e+-]+)", out17)
v17 = float(m17.group(1)); assert v17 > 100
ej("Sauer ejemplo 8.6 (condición CFL)",
r"""
Escriba un programa que resuelva $u_{tt}=c^2u_{xx}$ en $0\le x\le1$, $0\le t\le1$, con $u(x,0)=\sin\pi x$, $u_t(x,0)=0$ y extremos fijos en cero, y que reporte $\max_i|w_{i,j}|$ en varios pasos, para

a) $c=2$, $h=0.05$, $k=0.025$; \quad b) $c=2$, $h=0.05$, $k=0.032$; \quad c) $c=6$, $h=0.05$, $k=0.008$.

Calcule el número CFL de cada caso y relacione los resultados con la estabilidad. Para guardar memoria, use solo tres vectores (los niveles $j-1$, $j$ y $j+1$).
""", SAU + "ejemplo 8.6 y figuras 8.10 y 8.11, pp. 395--397.",
codigo("U7-onda-cfl.py") + salida("U7-onda-cfl.py") + r"""
Con CFL $=1$ y $0.96$ (casos a y c) el máximo se mantiene acotado por 1, como la solución exacta $\sin\pi x\cos c\pi t$. Con CFL $=1.28$ (caso b) el método es inestable: los errores de redondeo del modo más oscilante se multiplican en cada paso por un factor de hasta """ + num(g13, 2) + r""" (ejercicio sobre el análisis de von Neumann) y en $t\approx1$ el máximo llega a """ + num(v17, 0) + r""", cuando la solución exacta no pasa de 1; es la figura 8.10(b) de Sauer. En el caso c), con $c=6$, la onda oscila tres veces por unidad de tiempo (figura 8.11) y el paso tuvo que reducirse en proporción a $c$ para cumplir $ck\le h$.
""")

# ================================================================== APLICACIÓN
def neumann2(f, alpha, l, m, k, N):
    """Método explícito con du/dx = 0 en ambos extremos (nodos imaginarios); g = 0."""
    h = l / m; s2 = (alpha * k / h) ** 2; x = h * np.arange(m + 1)
    W = np.zeros((N + 1, m + 1)); W[0] = f(x)
    def lap(w):
        e = np.concatenate(([w[1]], w, [w[-2]])); return e[2:] + e[:-2]
    W[1] = (1 - s2) * W[0] + s2 / 2 * lap(W[0])
    for j in range(1, N):
        W[j + 1] = 2 * (1 - s2) * W[j] + s2 * lap(W[j]) - W[j - 1]
    return W

p0 = 0.9
f18 = lambda x: p0 * np.cos(2 * pi * x)
x18, W18, _ = onda(f18, Z, 1, 1, 10, 0.1, 10, izq=lambda t: p0, der=lambda t: p0)
cerca(W18[5, 5], 0.9, 1e-9); cerca(W18[10, 5], 2.7, 1e-9)
ej("Burden 12.3 ej. 7a",
r"""
La presión del aire $p(x,t)$ en un tubo de órgano cumple la ecuación de onda
\[
\frac{\partial^2p}{\partial x^2}=\frac1{c^2}\frac{\partial^2p}{\partial t^2},\qquad 0<x<l,\ t>0,
\]
donde $l$ es la longitud del tubo y $c$ una constante física. Si el tubo está abierto en ambos extremos, $p(0,t)=p_0$ y $p(l,t)=p_0$. Con $c=1$, $l=1$, $p_0=0.9$ y condiciones iniciales $p(x,0)=p_0\cos2\pi x$, $\dfrac{\partial p}{\partial t}(x,0)=0$:

a) Explique cómo modificar el algoritmo explícito para fronteras distintas de cero.

b) Aproxime $p(0.5,\,0.5)$ y $p(0.5,\,1)$ con $h=k=0.1$.

c) Interprete el resultado.
""", BU + "ejercicio 7a del conjunto 12.3, p. 745 (respuesta en p. 859).",
r"""
a) En cada nivel de tiempo se fijan $w_{0,j}=p_0$ y $w_{m,j}=p_0$; las fórmulas de los nodos interiores no cambian, porque ya usan $w_{0,j}$ y $w_{m,j}$ como vecinos.

b) $\lambda=ck/h=1$, así que $w_{i,1}=\frac12(f_{i+1}+f_{i-1})$ y $w_{i,j+1}=w_{i+1,j}+w_{i-1,j}-w_{i,j-1}$. Valores en $x=0.5$:
""" + tabla([("t", [0.1 * j for j in range(11)]), ("w(0.5,t)", [W18[j, 5] for j in range(11)])], d=4) + r"""
$p(0.5,\,0.5)\approx""" + num(W18[5, 5], 4) + r"""$ y $p(0.5,\,1)\approx""" + num(W18[10, 5], 4) + r"""$, como en el libro.

c) El dato inicial no es compatible con un estado de equilibrio: en el centro del tubo la presión empieza en $-0.9$ (pues $\cos\pi=-1$) y en los extremos se mantiene en $p_0=0.9$. La perturbación $p-p_0$ viaja y se refleja en los extremos abiertos; en $t=1$ la onda reflejada llega al centro y la presión alcanza $2.7=3p_0$. Con $\lambda=1$ estos valores son exactos en los nodos.
""")

x19, W19, _ = onda(f18, Z, 1, 1, 10, 0.1, 10, izq=lambda t: p0, neumann=True)
x19f, W19f, _ = onda(f18, Z, 1, 1, 1000, 0.001, 1000, izq=lambda t: p0, neumann=True)
cerca(W19[10, 5], 0.9, 1e-9); cerca(W19f[1000, 500], 0.9, 1e-6)
ej("Burden 12.3 ej. 7b",
r"""
Para el tubo de órgano del problema anterior ($p_{xx}=p_{tt}/c^2$, $c=1$, $l=1$, $p_0=0.9$, $p(x,0)=p_0\cos2\pi x$, $p_t(x,0)=0$), suponga ahora que el tubo está cerrado en $x=l$:
\[
p(0,t)=p_0,\qquad \frac{\partial p}{\partial x}(l,t)=0 .
\]
a) Modifique el método explícito para la condición en $x=l$ usando un nodo imaginario $w_{m+1,j}$.

b) Aproxime $p(0.5,\,0.5)$ y $p(0.5,\,1)$ con $h=k=0.1$.

c) El libro da $p(0.5,\,0.5)\approx0.9$ y $p(0.5,\,1)\approx0.9187927$. Compare con su resultado y con una malla mucho más fina ($h=k=0.001$).
""", BU + "ejercicio 7b del conjunto 12.3, p. 745 (respuesta en p. 859).",
r"""
a) La diferencia centrada $\frac{w_{m+1,j}-w_{m-1,j}}{2h}=0$ da $w_{m+1,j}=w_{m-1,j}$. El nodo $x=l$ pasa a ser incógnita:
\[
w_{m,j+1}=2(1-\lambda^2)w_{m,j}+2\lambda^2w_{m-1,j}-w_{m,j-1},\qquad w_{m,1}=(1-\lambda^2)f(l)+\lambda^2f(x_{m-1})+kg(l).
\]
b) Con $\lambda=1$: $p(0.5,\,0.5)\approx""" + num(W19[5, 5], 4) + r"""$ y $p(0.5,\,1)\approx""" + num(W19[10, 5], 4) + r"""$.

c) El primer valor coincide con el libro; el segundo no: obtenemos """ + num(W19[10, 5], 4) + r""" y no 0.9187927. Con la malla fina ($h=k=0.001$) el resultado es """ + num(W19f[1000, 500], 6) + r""", lo que confirma 0.9. No fue posible reproducir la cifra del libro con las variantes razonables de la condición de frontera (nodo imaginario o $w_{m,j}=w_{m-1,j}$); conviene tomarla con reserva. Físicamente, en el extremo cerrado la onda se refleja sin cambiar de signo, a diferencia del extremo abierto, y por eso en $t=1$ el centro vuelve a $p_0$ en lugar de llegar a $3p_0$.
""")

LC = 0.3 * 0.1; al20 = 1 / math.sqrt(LC)
fV = lambda x: 110 * np.sin(pi * x / 200)
x20, W20, lam20 = onda(fV, Z, al20, 200, 20, 0.1, 5)
V20 = lambda x, t: 110 * np.sin(pi * x / 200) * np.cos(pi * al20 * t / 200)
e20 = max(abs(W20[2] - V20(x20, 0.2)).max(), abs(W20[5] - V20(x20, 0.5)).max())
sel20 = [5, 10, 15]
ej("Burden 12.3 ej. 8 (voltaje)",
r"""
En una línea de transmisión sin pérdidas de longitud $l$, el voltaje cumple
\[
\frac{\partial^2V}{\partial x^2}=LC\,\frac{\partial^2V}{\partial t^2},\qquad 0<x<l,\ t>0,
\]
donde $L$ es la inductancia y $C$ la capacitancia por unidad de longitud. La línea mide 200 ft, $C=0.1$ F/ft, $L=0.3$ H/ft, y
\[
V(0,t)=V(200,t)=0,\qquad V(x,0)=110\sin\frac{\pi x}{200},\qquad \frac{\partial V}{\partial t}(x,0)=0 .
\]
a) Escriba la ecuación en la forma $V_{tt}=\alpha^2V_{xx}$ y calcule $\lambda$ para $h=10$ y $k=0.1$.

b) Aproxime el voltaje en $t=0.2$ y $t=0.5$ y compárelo con la solución exacta
\[
V=110\sin\frac{\pi x}{200}\cos\frac{\pi\alpha t}{200}.
\]

c) ¿Cuál es el periodo de oscilación del voltaje? ¿Es razonable el intervalo de tiempo pedido?
""", BU + "ejercicio 8 del conjunto 12.3, pp. 745--746.",
r"""
a) $\alpha^2=1/(LC)=1/0.03=""" + num(al20 ** 2, 4) + r"""$, $\alpha=""" + num(al20, 4) + r"""$ ft/s, y $\lambda=\alpha k/h=""" + num(lam20, 5) + r"""\le1$: estable.

b) Voltaje (V) en algunos puntos:
""" + tabla([("x\\ (\\text{ft})", [x20[i] for i in sel20]), ("V(x,0.2)", [W20[2, i] for i in sel20]), ("V(x,0.5)", [W20[5, i] for i in sel20]),
             (r"\text{exacta},\ t=0.5", [V20(x20[i], 0.5) for i in sel20])], d=4) + r"""
El error máximo es """ + sig(e20, 2) + r"""~V: con $\lambda$ tan pequeño, el error de truncamiento en el tiempo es despreciable y queda el error espacial $O(h^2)$.

c) El periodo es $T=2\pi\big/\left(\frac{\pi\alpha}{200}\right)=\frac{400}{\alpha}=""" + num(400 / al20, 1) + r"""$ s. En 0.5 s el voltaje apenas cambia (en el centro baja de 110 a """ + num(W20[5, 10], 2) + r"""~V): para ver una oscilación completa habría que simular unos 70 s, y con $\lambda=0.058$ podría usarse un paso unas 17 veces mayor sin perder la estabilidad.
""")

fI = lambda x: 5.5 * np.cos(pi * x / 200)
x21, W21, _ = onda(fI, Z, al20, 200, 20, 0.1, 5)
W21n = neumann2(fI, al20, 200, 20, 0.1, 5)
cerca(W21n[5, 0], 5.5 * np.cos(pi * al20 * 0.5 / 200), 1e-3)
ej("Burden 12.3 ej. 8 (corriente)",
r"""
En la misma línea de transmisión ($l=200$ ft, $LC=0.03$), la corriente cumple $i_{xx}=LC\,i_{tt}$ con
\[
i(0,t)=i(200,t)=0,\qquad i(x,0)=5.5\cos\frac{\pi x}{200},\qquad \frac{\partial i}{\partial t}(x,0)=0 .
\]
a) Verifique si las condiciones iniciales y de frontera son compatibles en $x=0$ y $x=200$. ¿Qué consecuencia tiene?

b) Aproxime la corriente en $t=0.2$ y $t=0.5$ con $h=10$ y $k=0.1$, y describa lo que ocurre cerca de los extremos.

c) Si la línea está en cortocircuito en ambos extremos ($V=0$), ¿qué condición de frontera debe cumplir la corriente? Use las ecuaciones de la línea, $\dfrac{\partial V}{\partial x}=-L\dfrac{\partial i}{\partial t}$ y $\dfrac{\partial i}{\partial x}=-C\dfrac{\partial V}{\partial t}$, y resuelva con esa condición.
""", BU + "ejercicio 8 del conjunto 12.3, pp. 745--746.",
r"""
a) En $x=0$, $i(0,0)=5.5$, pero la condición de frontera exige $i(0,t)=0$; en $x=200$, $i(200,0)=-5.5$ frente a 0. Los datos son incompatibles: la solución exacta es discontinua en las esquinas $(0,0)$ y $(200,0)$, y desde ellas salen saltos de corriente que viajan hacia el interior con velocidad $\alpha=""" + num(al20, 3) + r"""$ ft/s. (La serie de Fourier en senos de $\cos(\pi x/200)$ converge lentamente, como la de una función con saltos.)

b) Corriente (A) en los nodos más cercanos a los extremos y en el centro:
""" + tabla([("x\\ (\\text{ft})", [x21[i] for i in (1, 2, 10, 18, 19)]), ("i(x,0.2)", [W21[2, i] for i in (1, 2, 10, 18, 19)]), ("i(x,0.5)", [W21[5, i] for i in (1, 2, 10, 18, 19)])], d=4) + r"""
En el centro la corriente es nula desde el inicio ($\cos\frac\pi2=0$) y sigue así. En los nodos junto a los extremos el método ya mueve la corriente, aunque en 0.5 s el frente real solo recorre $\alpha t\approx""" + num(al20 * 0.5, 1) + r"""$ ft, menos de un paso de malla: el esquema reparte el salto en varios nodos y la solución cerca de los extremos es poco confiable.

c) Si $V(0,t)=0$ para todo $t$, entonces $\partial V/\partial t=0$ en $x=0$ y, por la segunda ecuación, $\partial i/\partial x=0$ en $x=0$; igual en $x=200$. La condición correcta para la corriente es de derivada nula, y la corriente inicial $5.5\cos\frac{\pi x}{200}$ sí la cumple. Con nodos imaginarios en los dos extremos ($w_{-1,j}=w_{1,j}$, $w_{m+1,j}=w_{m-1,j}$) y $h=10$, $k=0.1$, la corriente en $t=0.5$ es $i(0,\,0.5)=""" + num(W21n[5, 0], 4) + r"""$ y $i(10,\,0.5)=""" + num(W21n[5, 1], 4) + r"""$, frente a la solución exacta $5.5\cos\frac{\pi x}{200}\cos\frac{\pi\alpha t}{200}$, que da """ + num(5.5 * np.cos(pi * al20 * 0.5 / 200), 4) + r""" y """ + num(5.5 * np.cos(pi * 10 / 200) * np.cos(pi * al20 * 0.5 / 200), 4) + r""". Con datos compatibles el método funciona bien; el enunciado del libro, con $i=0$ en los extremos, describe una línea en circuito abierto, que no es compatible con el voltaje dado.
""")

# ------------------------------------------------------------------ SALIDA
if __name__ == "__main__":
    escribir(EJ, BANCO, "hi", "EDP hiperbólicas: ecuación de onda y condición CFL",
             {"basico": [1, 2, 3, 4, 5], "intermedio": [6, 7, 8, 9],
              "avanzado": [10, 11, 12, 13], "codigo": [14, 15, 16, 17],
              "aplicacion": [18, 19, 20, 21]}, "gen_hiperbolicas.py")
    print(len(EJ), "ejercicios")
