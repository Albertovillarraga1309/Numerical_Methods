"""Genera bancos/U7-elipticas (ejercicios.tex y niveles.tex) y ejecuta los programas de codigo/.
Ejecutar: python3 verificacion/U7/gen_elipticas.py
Todas las cifras se calculan aquí con NumPy (solución directa de cada malla y método de Liebmann).
Se comprobaron contra los resultados publicados: ejemplos 29.1 a 29.4 y sección 32.2 de Chapra,
y las respuestas del conjunto 12.1 de Burden (ejercicios 1, 3 y 7)."""
import math
import os
import numpy as np
from lib7 import *

BANCO = "U7-elipticas"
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

LAPLACE5 = r"""\[
T_{i,j}=\frac{T_{i+1,j}+T_{i-1,j}+T_{i,j+1}+T_{i,j-1}}{4}
\]"""
FIG294 = (r"placa cuadrada de $40\times40$ cm de la figura 29.4 de Chapra y Canale (malla de $3\times3$ nodos interiores, "
          r"$\Delta x=\Delta y=10$ cm)")

def nodo_txt(i, j):
    return f"T_{{{i}{j}}}"

def ecuaciones(M, nombres=None, d=4, escala=1.0):
    """Ecuaciones del sistema A T = b de una malla, una por línea (multiplicadas por 'escala')."""
    A, b = M.sistema(); A = A * escala; b = b * escala
    L = []
    for r, (i, j) in enumerate(M.nodos):
        t = ""
        for c, (p, q) in enumerate(M.nodos):
            a = A[r, c]
            if abs(a) < 1e-12:
                continue
            s = "-" if a < 0 else "+"
            mag = "" if abs(abs(a) - 1) < 1e-12 else num(abs(a), d)
            t += f"{s}{mag}{nodo_txt(p, q)}"
        L.append(t.lstrip("+") + "&=" + num(b[r], d))
    return r"\[\begin{aligned}" + r"\\ ".join(L) + r"\end{aligned}\]"

# ================================================================== BÁSICO
# 1. Chapra PT8.1: orden, linealidad y clasificación
ej("Chapra PT8.1 clasificación",
r"""
Considere las ecuaciones diferenciales parciales
\[
\text{(i)}\ \frac{\partial^2u}{\partial x^2}+2xy\frac{\partial^2u}{\partial y^2}+u=1,\qquad
\text{(ii)}\ \frac{\partial^3u}{\partial x^2\partial y}+x\frac{\partial^2u}{\partial y^2}+8u=5y,
\]
\[
\text{(iii)}\ \left(\frac{\partial^2u}{\partial x^2}\right)^3+6\frac{\partial^3u}{\partial x\partial y^2}=x,\qquad
\text{(iv)}\ \frac{\partial^2u}{\partial x^2}+xu\frac{\partial u}{\partial y}=x .
\]
a) Indique el orden de cada ecuación y si es lineal o no lineal. Justifique.

b) La ecuación (i) es lineal de segundo orden y tiene la forma $A\,u_{xx}+B\,u_{xy}+C\,u_{yy}+D=0$. Calcule $B^2-4AC$ y determine en qué regiones del plano $xy$ es elíptica, parabólica o hiperbólica.

c) Clasifique la ecuación de Laplace $T_{xx}+T_{yy}=0$, la ecuación de conducción del calor $\partial T/\partial t=k'\,\partial^2T/\partial x^2$ y la ecuación de onda $\partial^2y/\partial x^2=(1/c^2)\,\partial^2y/\partial t^2$, e indique qué tipo de problema de ingeniería describe cada una.
""", CH + "ecuaciones PT8.3 a PT8.7 (p. 657) y tabla PT8.1 (p. 658); el inciso b) se agregó.",
r"""
a) El orden es el de la derivada de mayor orden y una EDP es lineal si lo es en $u$ y en todas sus derivadas, con coeficientes que solo dependen de $x$ y $y$:
\begin{itemize}[nosep]
\item (i) segundo orden, lineal (el coeficiente $2xy$ depende solo de las variables independientes).
\item (ii) tercer orden, lineal.
\item (iii) tercer orden, no lineal: $u_{xx}$ aparece elevada al cubo.
\item (iv) segundo orden, no lineal: el término $xu\,u_y$ multiplica la incógnita por su derivada.
\end{itemize}
b) $A=1$, $B=0$, $C=2xy$: \ $B^2-4AC=-8xy$.
\begin{itemize}[nosep]
\item Elíptica donde $xy>0$ (primer y tercer cuadrantes).
\item Hiperbólica donde $xy<0$ (segundo y cuarto cuadrantes).
\item Parabólica sobre los ejes ($x=0$ o $y=0$).
\end{itemize}
Como $C$ depende de $x$ y $y$, la categoría cambia con la posición, tal como advierte el libro (p. 658).

c) Laplace: $A=C=1$, $B=0$, $B^2-4AC=-4<0$, elíptica (estado estacionario con dos dimensiones espaciales, por ejemplo la temperatura de una placa). Calor, con variables $(x,t)$: $A=k'$, $B=C=0$, $B^2-4AC=0$, parabólica (problemas de propagación que cambian en el tiempo, por ejemplo una barra que se calienta). Onda: $A=1$, $B=0$, $C=-1/c^2$, $B^2-4AC=4/c^2>0$, hiperbólica (vibraciones, por ejemplo una cuerda).
""")

# 2. Burden 12.1 ej. 1
h2 = 0.5
g2 = lambda x, y: (x - y) ** 2
T2 = np.zeros((3, 5))
for i in range(3):
    T2[i, 0] = g2(i * h2, 0); T2[i, 4] = g2(i * h2, 2)
for j in range(5):
    T2[0, j] = g2(0, j * h2); T2[2, j] = g2(1, j * h2)
M2 = Malla(2, 4, [(1, 1), (1, 2), (1, 3)], lambda T, i, j: (T[i + 1, j] + T[i - 1, j] + T[i, j + 1] + T[i, j - 1] - h2 * h2 * 4) / 4, T2)
S2 = M2.directa()
for j in (1, 2, 3):
    cerca(S2[1, j], g2(.5, j * h2), 1e-12)
ej("Burden 12.1 ej. 1",
r"""
Aproxime la solución de la ecuación de Poisson
\[
\frac{\partial^2u}{\partial x^2}+\frac{\partial^2u}{\partial y^2}=4,\qquad 0<x<1,\quad 0<y<2,
\]
con $u(x,0)=x^2$, $u(x,2)=(x-2)^2$, $u(0,y)=y^2$ y $u(1,y)=(y-1)^2$. Use $h=k=\tfrac12$ y la ecuación en diferencias de cinco puntos
\[
4w_{i,j}-\left(w_{i+1,j}+w_{i-1,j}+w_{i,j+1}+w_{i,j-1}\right)=-h^2f(x_i,y_j).
\]
Compare con la solución exacta $u(x,y)=(x-y)^2$.
""", BU + "ejercicio 1 del conjunto 12.1, p. 723.",
r"""
Con $h=k=0.5$ los nodos interiores son $(0.5,\,0.5)$, $(0.5,\,1)$ y $(0.5,\,1.5)$, es decir $w_{11}$, $w_{12}$ y $w_{13}$. El lado derecho es $-h^2f=-(0.25)(4)=-1$. Valores de borde que se necesitan: $u(0,0.5)=0.25$, $u(1,0.5)=0.25$, $u(0.5,0)=0.25$; $u(0,1)=1$, $u(1,1)=0$; $u(0,1.5)=2.25$, $u(1,1.5)=0.25$, $u(0.5,2)=2.25$.
\[
\begin{aligned}
4w_{11}-w_{12}&=-1+0.25+0.25+0.25=-0.25\\
-w_{11}+4w_{12}-w_{13}&=-1+1+0=0\\
-w_{12}+4w_{13}&=-1+2.25+0.25+2.25=3.75
\end{aligned}
\]
Solución: $w_{11}=""" + num(S2[1, 1], 6) + r"$, $w_{12}=" + num(S2[1, 2], 6) + r"$, $w_{13}=" + num(S2[1, 3], 6) + r"""$, que coinciden exactamente con $u(0.5,0.5)=0$, $u(0.5,1)=0.25$ y $u(0.5,1.5)=1$.

La aproximación es exacta porque el error de truncamiento de las diferencias centradas depende de $\partial^4u/\partial x^4$ y $\partial^4u/\partial y^4$, que son cero para un polinomio de segundo grado.
""")

# 3. Chapra sección 29.2.1: sistema directo de la figura 29.4
T3 = placa(4, 4, 0, 100, 75, 50)
M3 = Malla(4, 4, interiores(4, 4), regla_laplace, T3)
S3 = M3.directa()
A3, b3 = M3.sistema()
ej("Chapra 29.2.1 sistema directo",
r"""
La """ + FIG294 + r""" tiene el borde superior a 100~°C, el inferior a 0~°C, el izquierdo a 75~°C y el derecho a 50~°C. En cada nodo interior la ecuación de Laplace se aproxima por
\[
T_{i+1,j}+T_{i-1,j}+T_{i,j+1}+T_{i,j-1}-4T_{i,j}=0 .
\]
a) Escriba la ecuación de los nodos $(1,1)$, $(2,2)$ y $(3,3)$ pasando los valores de borde al lado derecho.

b) Plantee el sistema de $9\times9$ en forma matricial (numere los nodos por filas, de abajo hacia arriba) y resuélvalo con su calculadora o con Python.

c) Verifique que ninguna temperatura interior es mayor que la máxima del borde ni menor que la mínima.
""", CH + "sección 29.2.1, ecuaciones 29.8 a 29.10, pp. 665--666 (figura 29.4).",
r"""
a) $(1,1)$: \ $T_{21}+T_{01}+T_{12}+T_{10}-4T_{11}=0$ con $T_{01}=75$ y $T_{10}=0$: \ $4T_{11}-T_{21}-T_{12}=75$.

$(2,2)$: no tiene vecinos en el borde: \ $4T_{22}-T_{12}-T_{32}-T_{21}-T_{23}=0$.

$(3,3)$: $T_{43}=50$ y $T_{34}=100$: \ $4T_{33}-T_{23}-T_{32}=150$.

b) Con el orden $T_{11},T_{21},T_{31},T_{12},T_{22},T_{32},T_{13},T_{23},T_{33}$ (ecuación 29.10 del libro):
\[
""" + bmat(4 * A3, 0) + r"""\{T\}=""" + vec(4 * b3, 0) + r"""
\]
""" + "Solución:" + tabla_malla(S3, [1, 2, 3], [1, 2, 3], d=4) + r"""
c) Todas las temperaturas están entre 0 y 100~°C: cada nodo es el promedio de sus cuatro vecinos, de modo que los extremos están en el borde. Las temperaturas aumentan hacia la esquina superior izquierda (bordes de 100 y 75~°C). El método de Liebmann del ejemplo 29.1 del libro llega a valores muy cercanos ($T_{11}=43.00$, $T_{22}=56.11$, $T_{33}=69.71$), que difieren de estos en menos del 1~\%, porque se detuvo con $\varepsilon_s=1$~\%.
""")

# 4. Chapra 29.2: primera iteración de Liebmann (λ = 1.2)
T4 = placa(4, 4, 0, 120, 60, 50)
M4 = Malla(4, 4, interiores(4, 4), regla_laplace, T4)
L4, it4, ea4, H4 = M4.liebmann(1.2, es=1, guardar=2)
it1, it2 = H4[0][0], H4[1][0]
pasos4 = []
T = T4.copy()
for (i, j) in interiores(4, 4):
    prom = regla_laplace(T, i, j); nuevo = 1.2 * prom - 0.2 * T[i, j]
    pasos4.append(rf"T_{{{i}{j}}}&=\frac{{{num(T[i+1,j],4)}+{num(T[i-1,j],4)}+{num(T[i,j+1],4)}+{num(T[i,j-1],4)}}}{{4}}={num(prom,5)}\ \Rightarrow\ 1.2({num(prom,5)})-0.2(0)={num(nuevo,5)}")
    T[i, j] = nuevo
assert np.allclose(T, it1)
ea11 = abs((it2[1, 1] - it1[1, 1]) / it2[1, 1]) * 100
ej("Chapra 29.2 primera iteración",
r"""
La """ + FIG294 + r""" tiene ahora el borde superior a 120~°C, el izquierdo a 60~°C, el derecho a 50~°C y el inferior a 0~°C. Se resolverá con el método de Liebmann (Gauss-Seidel) con sobrerrelajación:
""" + LAPLACE5 + r"""
\[
T_{i,j}^{\text{nuevo}}=\lambda\,T_{i,j}^{\text{nuevo}}+(1-\lambda)\,T_{i,j}^{\text{anterior}},\qquad \lambda=1.2 .
\]
a) Partiendo de todas las temperaturas interiores en cero, haga a mano la primera iteración: recorra los nodos por filas, de abajo hacia arriba y de izquierda a derecha, y use cada valor nuevo apenas lo calcule.

b) Haga el cálculo de $T_{11}$ en la segunda iteración y su error relativo porcentual aproximado $(\varepsilon_a)_{11}$.
""", CH + "problema 29.2, p. 676 (aquí se piden las dos primeras iteraciones; el problema completo está en otro ejercicio del banco).",
r"""
a) Primera iteración:
\[\begin{aligned}""" + r"\\ ".join(pasos4) + r"""\end{aligned}\]
Todos los $\varepsilon_a$ de la primera iteración son 100~\%, porque los valores anteriores eran cero.

b) $T_{11}=1.2\cdot\dfrac{""" + num(it1[2, 1], 5) + "+60+" + num(it1[1, 2], 5) + r"+0}{4}-0.2(" + num(it1[1, 1], 5) + ")=" + num(it2[1, 1], 5) + r"""$, \ $(\varepsilon_a)_{11}=\left|\dfrac{""" + num(it2[1, 1], 5) + "-" + num(it1[1, 1], 5) + "}{" + num(it2[1, 1], 5) + r"}\right|\times100=" + num(ea11, 2) + r"""$~\%.

Como es mayor que 1~\%, hay que seguir iterando; el proceso termina en la iteración """ + str(it4) + r""" (ver el problema completo).
""")

# 5. Flujos con las temperaturas del ejemplo 29.3 (borde inferior aislado)
T5 = placa(4, 4, 0, 100, 75, 50)
vals5 = {(1, 0): 71.91, (2, 0): 67.01, (3, 0): 59.54, (1, 1): 72.81, (2, 1): 68.31, (3, 1): 60.57,
         (1, 2): 76.01, (2, 2): 72.84, (3, 2): 64.42, (1, 3): 83.41, (2, 3): 82.63, (3, 3): 74.26}
for k, v in vals5.items():
    T5[k] = v
# comprobación: la solución exacta del sistema coincide con los valores publicados
def regla5(T, i, j):
    if j == 0:
        return (T[i + 1, 0] + T[i - 1, 0] + 2 * T[i, 1]) / 4
    return regla_laplace(T, i, j)
S5 = Malla(4, 4, [(i, j) for j in range(0, 4) for i in range(1, 4)], regla5, placa(4, 4, 0, 100, 75, 50)).directa()
for k, v in vals5.items():
    cerca(S5[k], v, 0.006)
f5 = {p: flujos(T5, *p, 10, 10, 0.49) for p in [(1, 1), (2, 2), (3, 1)]}
# en el borde aislado: imagen T_{i,-1} = T_{i,1}
T5g = np.vstack([T5.T[1:2], T5.T]).T  # columna j=-1 al inicio
qx20 = -0.49 * (T5[3, 0] - T5[1, 0]) / 20
def txt_flujo(p, f):
    i, j = p; qx, qy, qn, th = f
    return (rf"\text{{Nodo }}({i},{j}):&\quad q_x=-0.49\,\frac{{{num(T5[i+1,j],2)}-{num(T5[i-1,j],2)}}}{{2(10)}}={num(qx,4)},\quad "
            rf"q_y=-0.49\,\frac{{{num(T5[i,j+1],2)}-{num(T5[i,j-1],2)}}}{{2(10)}}={num(qy,4)}\\ "
            rf"&\quad q_n={num(qn,4)}\ \text{{cal/(cm}}^2\cdot\text{{s)}},\quad \theta={num(th,1)}^\circ")
ej("Chapra ej. 29.3 flujos",
r"""
La """ + FIG294 + r""" (bordes: superior 100~°C, izquierdo 75~°C, derecho 50~°C) tiene el borde inferior \emph{aislado}. Al resolverla se obtuvieron las temperaturas (°C)
\[
\begin{array}{c|ccc}
j=3 & 83.41 & 82.63 & 74.26\\
j=2 & 76.01 & 72.84 & 64.42\\
j=1 & 72.81 & 68.31 & 60.57\\
j=0\ (\text{aislado}) & 71.91 & 67.01 & 59.54\\ \hline
 & i=1 & i=2 & i=3
\end{array}
\]
La placa es de aluminio, $k'=0.49$ cal/(s$\cdot$cm$\cdot$°C). Con diferencias centradas,
\[
q_x=-k'\frac{T_{i+1,j}-T_{i-1,j}}{2\Delta x},\qquad q_y=-k'\frac{T_{i,j+1}-T_{i,j-1}}{2\Delta y},\qquad q_n=\sqrt{q_x^2+q_y^2},
\]
a) calcule $q_x$, $q_y$, $q_n$ y la dirección $\theta$ del flujo en los nodos $(1,1)$, $(2,2)$ y $(3,1)$;

b) explique por qué $q_y=0$ en los nodos del borde inferior y calcule $q_x$ en el nodo $(2,0)$.
""", CH + "ejemplo 29.3, pp. 669--670 (temperaturas de la figura 29.8) y ecuaciones 29.14 a 29.18 con los parámetros del ejemplo 29.2, pp. 667--668.",
r"""
a) Con $\Delta x=\Delta y=10$ cm (los flujos en cal/(cm$^2\cdot$s)):
\[\begin{aligned}""" + r"\\[4pt] ".join(txt_flujo(p, f5[p]) for p in [(1, 1), (2, 2), (3, 1)]) + r"""\end{aligned}\]
El ángulo se mide desde el eje $x$ positivo: $\theta=\tan^{-1}(q_y/q_x)$ si $q_x>0$ y se suma $180^\circ$ si $q_x<0$. Los flujos van hacia la derecha (hacia el borde de 50~°C) y apenas bajan: como el borde inferior no deja salir calor, el flujo corre casi paralelo a él.

b) En un borde aislado $\partial T/\partial y=0$; con el nodo imaginario $T_{i,-1}=T_{i,1}$ la diferencia centrada da $q_y=0$. En $(2,0)$: $q_x=-0.49\,\dfrac{59.54-71.91}{20}=""" + num(qx20, 4) + r"""$ cal/(cm$^2\cdot$s), dirigido hacia la derecha.
""")

# 6. Burden 12.1 ej. 2
g6 = lambda x, y: np.log(x * x + y * y)
h6 = 1 / 3
T6 = np.zeros((4, 4))
for i in range(4):
    T6[i, 0] = g6(1 + i * h6, 0); T6[i, 3] = g6(1 + i * h6, 1)
for j in range(4):
    T6[0, j] = g6(1, j * h6); T6[3, j] = g6(2, j * h6)
M6 = Malla(3, 3, interiores(3, 3), regla_laplace, T6)
S6 = M6.directa(); A6, b6 = M6.sistema()
ex6 = {(i, j): g6(1 + i * h6, j * h6) for (i, j) in interiores(3, 3)}
ej("Burden 12.1 ej. 2",
r"""
Aproxime la solución de la ecuación de Laplace
\[
\frac{\partial^2u}{\partial x^2}+\frac{\partial^2u}{\partial y^2}=0,\qquad 1<x<2,\quad 0<y<1,
\]
con $u(x,0)=2\ln x$, $u(x,1)=\ln(x^2+1)$, $u(1,y)=\ln(y^2+1)$ y $u(2,y)=\ln(y^2+4)$. Use $h=k=\tfrac13$ (cuatro nodos interiores), plantee el sistema de ecuaciones y resuélvalo. Compare con la solución exacta $u(x,y)=\ln(x^2+y^2)$.
""", BU + "ejercicio 2 del conjunto 12.1, p. 723.",
r"""
Nodos interiores: $x_1=4/3$, $x_2=5/3$; $y_1=1/3$, $y_2=2/3$. Valores de borde (6 decimales): """ +
", ".join(rf"$u({nm})={num(v,6)}$" for nm, v in [("4/3,0", T6[1, 0]), ("5/3,0", T6[2, 0]), ("1,1/3", T6[0, 1]), ("1,2/3", T6[0, 2]), ("2,1/3", T6[3, 1]), ("2,2/3", T6[3, 2]), ("4/3,1", T6[1, 3]), ("5/3,1", T6[2, 3])]) + r""".

Sistema ($4w_{ij}$ menos sus vecinos interiores igual a la suma de sus vecinos de borde), con el orden $w_{11},w_{21},w_{12},w_{22}$:
\[
""" + bmat(4 * A6, 0) + r"\begin{bmatrix}w_{11}\\ w_{21}\\ w_{12}\\ w_{22}\end{bmatrix}=" + vec(4 * b6, 6) + r"""
\]
""" + tabla([("(x,y)", ["(4/3,1/3)", "(5/3,1/3)", "(4/3,2/3)", "(5/3,2/3)"]), (r"w", [S6[p] for p in interiores(3, 3)]),
             (r"u\ \text{exacta}", [ex6[p] for p in interiores(3, 3)]), (r"|u-w|", [sig(abs(S6[p] - ex6[p]), 3) for p in interiores(3, 3)])], d=6) + r"""
Los errores son del orden de $10^{-4}$: el esquema de cinco puntos es de segundo orden, y con solo cuatro nodos interiores ya da tres cifras correctas.
""")

# ================================================================== INTERMEDIO
# 7. Chapra 29.2 completo
D4 = M4.directa()
ej("Chapra 29.2",
r"""
Use el método de Liebmann para calcular la temperatura de la """ + FIG294 + r""", con el borde superior a 120~°C, el izquierdo a 60~°C, el derecho a 50~°C y el inferior a 0~°C. Use un factor de sobrerrelajación $\lambda=1.2$, parta de cero en todos los nodos interiores e itere hasta que el error relativo porcentual aproximado de todos los nodos sea menor que $\varepsilon_s=1$~\%. Recorra los nodos por filas, de abajo hacia arriba.

a) Muestre los resultados de la primera iteración y de la última, con el número de iteraciones.

b) Compare con la solución directa del sistema de $9\times9$ y comente.
""", CH + "problema 29.2, p. 676.",
r"""
a) Primera iteración:""" + tabla_malla(it1, [1, 2, 3], [1, 2, 3], d=4) + r"""Segunda iteración:""" + tabla_malla(it2, [1, 2, 3], [1, 2, 3], d=4) +
r"""El criterio se cumple en la iteración """ + str(it4) + r""" (error máximo """ + num(ea4, 3) + r"""~\%):""" + tabla_malla(L4, [1, 2, 3], [1, 2, 3], d=4) + r"""
b) Solución directa (eliminación de Gauss):""" + tabla_malla(D4, [1, 2, 3], [1, 2, 3], d=4) + r"""
La mayor diferencia es """ + num(np.abs(L4 - D4).max(), 3) + r"""~°C: el criterio $\varepsilon_s=1$~\% controla el cambio entre iteraciones, no el error verdadero, pero aquí este también es menor que 1~\%. Frente al ejemplo 29.1 (borde superior a 100~°C e izquierdo a 75~°C), la placa está más caliente arriba y más fría a la izquierda, como se esperaba.
""")

# 8. Chapra 29.3: flujos del problema 29.2
filas8 = []
for (i, j) in interiores(4, 4):
    qx, qy, qn, th = flujos(L4, i, j, 10, 10, 0.49)
    filas8.append((f"({i},{j})", qx, qy, qn, th))
ej("Chapra 29.3",
r"""
Con las temperaturas del problema anterior (placa de la figura 29.4 con el borde superior a 120~°C, el izquierdo a 60~°C, el derecho a 50~°C y el inferior a 0~°C, resuelta con Liebmann, $\lambda=1.2$ y $\varepsilon_s=1$~\%)
""" + tabla_malla(L4, [1, 2, 3], [1, 2, 3], d=4) + r"""
calcule el flujo de calor en los nueve nodos interiores: $q_x$, $q_y$, $q_n$ y su dirección $\theta$. La placa mide $40\times40$ cm ($\Delta x=\Delta y=10$ cm) y es de aluminio, $k'=0.49$ cal/(s$\cdot$cm$\cdot$°C). Describa cómo fluye el calor en la placa.
""", CH + "problema 29.3, p. 676 (el libro remite a los parámetros del ejemplo 29.3; los de flujo, $k'=0.49$ y la placa de 40 cm, están en el ejemplo 29.2, p. 668).",
r"""
\[
q_x=-k'\frac{T_{i+1,j}-T_{i-1,j}}{2\Delta x},\qquad q_y=-k'\frac{T_{i,j+1}-T_{i,j-1}}{2\Delta y},
\]
\[
q_n=\sqrt{q_x^2+q_y^2},\qquad
\theta=\tan^{-1}\frac{q_y}{q_x}\ (+180^\circ\ \text{si}\ q_x<0).
\]
Por ejemplo, en $(1,1)$: $q_x=-0.49\,\dfrac{""" + num(L4[2, 1], 4) + "-60}{20}=" + num(filas8[0][1], 4) + r"$, \ $q_y=-0.49\,\dfrac{" + num(L4[1, 2], 4) + "-0}{20}=" + num(filas8[0][2], 4) + r"""$.
""" + tabla([(r"\text{Nodo}", [f[0] for f in filas8]), ("q_x", [f[1] for f in filas8]), ("q_y", [f[2] for f in filas8]),
             ("q_n", [f[3] for f in filas8]), (r"\theta\ (^\circ)", [num(f[4], 1) for f in filas8])], d=4) + r"""
(flujos en cal/(cm$^2\cdot$s)). En todos los nodos $q_y<0$: el calor baja desde el borde superior (120~°C) hacia el inferior (0~°C), con $\theta$ cercano a $270^\circ$. Los flujos más intensos están junto a los bordes superior e inferior, donde los gradientes son mayores, y en la fila central el flujo es más débil. En las esquinas superiores el flujo se inclina hacia el borde más frío de los lados: hacia la izquierda en $(1,3)$ (borde de 60~°C) y hacia la derecha en $(3,3)$ (borde de 50~°C).
""")

# 9. Chapra 29.1: borde izquierdo aislado, superior a 150
T9 = placa(4, 4, 0, 150, 75, 50)
T9[0, 0] = 0; T9[0, 4] = 150
nodos9 = [(i, j) for j in range(1, 4) for i in range(0, 4)]
def regla9(T, i, j):
    if i == 0:
        return (2 * T[1, j] + T[0, j + 1] + T[0, j - 1]) / 4
    return regla_laplace(T, i, j)
M9 = Malla(4, 4, nodos9, regla9, T9)
L9, it9, ea9, H9 = M9.liebmann(1.2, es=1)
D9 = M9.directa()
ej("Chapra 29.1",
r"""
La """ + FIG294 + r""" tiene ahora el borde superior a 150~°C, el derecho a 50~°C, el inferior a 0~°C y el borde izquierdo \emph{aislado} ($\partial T/\partial x=0$).

a) Escriba la ecuación de un nodo $(0,j)$ del borde aislado usando un nodo imaginario $T_{-1,j}$. Tome las esquinas $T_{00}=0$ y $T_{04}=150$.

b) Resuelva con el método de Liebmann, con $\lambda=1.2$ y $\varepsilon_s=1$~\%, partiendo de cero. Recorra cada fila de $i=0$ a $i=3$, de abajo hacia arriba.

c) Compare con la solución directa del sistema y explique cómo cambia la distribución por el borde aislado.
""", CH + "problema 29.1, p. 676 (se fijaron las esquinas del borde aislado).",
r"""
a) La ecuación de Laplace en $(0,j)$ necesita $T_{-1,j}$. La derivada en el borde es cero: $\dfrac{T_{1,j}-T_{-1,j}}{2\Delta x}=0\Rightarrow T_{-1,j}=T_{1,j}$, y queda
\[
2T_{1,j}+T_{0,j+1}+T_{0,j-1}-4T_{0,j}=0\qquad\Longrightarrow\qquad T_{0,j}=\frac{2T_{1,j}+T_{0,j+1}+T_{0,j-1}}{4}.
\]
Hay 12 incógnitas: los 9 nodos interiores y los 3 del borde izquierdo.

b) Liebmann termina en la iteración """ + str(it9) + r""" (error máximo """ + num(ea9, 3) + r"""~\%):""" + tabla_malla(L9, [0, 1, 2, 3], [1, 2, 3], d=3) + r"""
c) Solución directa:""" + tabla_malla(D9, [0, 1, 2, 3], [1, 2, 3], d=3) + r"""
Diferencia máxima: """ + num(np.abs(L9 - D9).max(), 3) + r"""~°C. Las temperaturas del borde aislado ya no están fijas: quedan muy cerca de las de la columna vecina ($T_{0,j}\approx T_{1,j}$, porque la derivada es cero) y las isotermas llegan perpendiculares a ese borde. El calor entra por arriba (150~°C) y sale por abajo (0~°C) y por la derecha (50~°C); por el borde izquierdo no pasa calor.
""")

# 10. Chapra ejemplo 29.4: frontera irregular
a1 = 0.732; a2 = 1.0
c1 = 1 / (a1 * (a1 + a2)); c2 = 1 / (a2 * (a1 + a2))
T10 = placa(4, 4, 75, 100, 75, 50)
def regla10(T, i, j):
    if (i, j) == (1, 1):
        return (c1 * T[0, 1] + c2 * T[2, 1] + c1 * T[1, 0] + c2 * T[1, 2]) / (2 * (c1 + c2))
    return regla_laplace(T, i, j)
M10 = Malla(4, 4, interiores(4, 4), regla10, T10)
S10 = M10.directa()
libro10 = {(1, 1): 74.98, (2, 1): 72.76, (3, 1): 66.07, (1, 2): 77.23, (2, 2): 75.00, (3, 2): 66.52, (1, 3): 83.93, (2, 3): 83.48, (3, 3): 75.00}
for k, v in libro10.items():
    cerca(S10[k], v, 0.025)
ej("Chapra ej. 29.4",
r"""
En la placa de la figura 29.4 de Chapra y Canale ($3\times3$ nodos interiores, $\Delta x=\Delta y=10$ cm) la esquina inferior izquierda es un arco circular (figura 29.9 del libro), de modo que el nodo $(1,1)$ está a una distancia $\alpha_1\Delta x$ del borde por la izquierda y $\beta_1\Delta y$ por abajo, con $\alpha_1=\beta_1=0.732$; los demás vecinos están a la distancia normal ($\alpha_2=\beta_2=1$). Los bordes están a 100~°C arriba, 75~°C a la izquierda, 50~°C a la derecha y 75~°C abajo (también sobre el arco). Para un nodo junto a una frontera irregular,
\[
\frac{2}{\Delta x^2}\left[\frac{T_{i-1,j}-T_{i,j}}{\alpha_1(\alpha_1+\alpha_2)}+\frac{T_{i+1,j}-T_{i,j}}{\alpha_2(\alpha_1+\alpha_2)}\right]
+\frac{2}{\Delta y^2}\left[\frac{T_{i,j-1}-T_{i,j}}{\beta_1(\beta_1+\beta_2)}+\frac{T_{i,j+1}-T_{i,j}}{\beta_2(\beta_1+\beta_2)}\right]=0 .
\]
a) Escriba la ecuación del nodo $(1,1)$ con coeficiente $-4$ en $T_{11}$.

b) Plantee el sistema completo de $9\times9$, resuélvalo y compare con la placa con esquina recta.
""", CH + "ejemplo 29.4, pp. 671--672 (ecuación 29.24, p. 671; figura 29.9).",
r"""
a) $\dfrac1{\alpha_1(\alpha_1+\alpha_2)}=\dfrac1{0.732(1.732)}=""" + num(c1, 6) + r"""$ y $\dfrac1{\alpha_2(\alpha_1+\alpha_2)}=\dfrac1{1.732}=""" + num(c2, 6) + r"""$. Con $\Delta x=\Delta y$:
\[
""" + num(c1, 6) + r"(T_{01}-T_{11})+" + num(c2, 6) + r"(T_{21}-T_{11})+" + num(c1, 6) + r"(T_{10}-T_{11})+" + num(c2, 6) + r"""(T_{12}-T_{11})=0 .
\]
El coeficiente de $T_{11}$ es $-2(""" + num(c1, 6) + "+" + num(c2, 6) + ")=" + num(-2 * (c1 + c2), 5) + r"$; al multiplicar por $4/" + num(2 * (c1 + c2), 5) + r"""$:
\[
-4T_{11}+""" + num(4 * c2 / (2 * (c1 + c2)), 4) + r"T_{21}+" + num(4 * c2 / (2 * (c1 + c2)), 4) + r"T_{12}=-" + num(4 * c1 / (2 * (c1 + c2)), 4) + r"T_{01}-" + num(4 * c1 / (2 * (c1 + c2)), 4) + r"""T_{10},
\]
y con $T_{01}=T_{10}=75$, el lado derecho es $-""" + num(4 * c1 / (2 * (c1 + c2)) * 150, 2) + r"""$.

b) Los otros ocho nodos usan la ecuación de cinco puntos. Solución:""" + tabla_malla(S10, [1, 2, 3], [1, 2, 3], d=2) + r"""
Coincide con el libro, con dos observaciones: el texto da $T_{12}=74.23$, pero la figura 29.10 muestra 77.23, que es el valor correcto; y el libro obtiene $T_{11}=74.98$ porque redondea los coeficientes a 0.845 y 1.1547 (con más cifras, $T_{11}=""" + num(S10[1, 1], 2) + r"""$). El arco acerca el borde de 75~°C al nodo $(1,1)$, que por eso queda muy cerca de 75~°C. (En la matriz que imprime el libro, el último elemento de la diagonal aparece como $-4$; debe ser $4$.)
""")

# 11. Burden 12.1 ej. 7: cable coaxial (simetría)
Tc = np.full((6, 6), 110.)
unk11 = [(i, j) for j in range(1, 5) for i in range(1, 5) if not (i in (2, 3) and j in (2, 3))]
for i in (2, 3):
    for j in (2, 3):
        Tc[i, j] = 0
S11 = Malla(5, 5, unk11, regla_laplace, Tc).directa()
assert abs(S11[1, 1] - 88) < 1e-9 and abs(S11[2, 1] - 66) < 1e-9
ej("Burden 12.1 ej. 7",
r"""
Un cable coaxial tiene un conductor interior de sección cuadrada de 0.1 pulgadas de lado y un conductor exterior cuadrado de 0.5 pulgadas de lado, centrados. El potencial en la sección transversal entre ambos cumple la ecuación de Laplace; el conductor interior está a 0 V y el exterior a 110 V. Use una malla con $h=k=0.1$ pulgadas en la región $0\le x,y\le0.5$ (el conductor interior ocupa $0.2\le x,y\le0.3$).

a) ¿Cuántos nodos tienen potencial desconocido? Use la simetría del problema para reducir el número de incógnitas.

b) Plantee y resuelva las ecuaciones y dé el potencial en $(0.1,0.4)$, $(0.2,0.1)$ y $(0.4,0.2)$.
""", BU + "ejercicio 7 del conjunto 12.1, p. 724.",
r"""
a) La malla tiene $6\times6$ nodos; los del contorno exterior están a 110 V y los cuatro nodos $(0.2,0.2)$, $(0.2,0.3)$, $(0.3,0.2)$, $(0.3,0.3)$ pertenecen al conductor interior (0 V). Quedan $16-4=12$ incógnitas. Por la simetría respecto a las rectas $x=0.25$, $y=0.25$ y las diagonales, solo hay dos valores distintos:
\begin{itemize}[nosep]
\item $a$: los cuatro nodos de las esquinas del anillo, como $(0.1,0.1)$ y $(0.1,0.4)$;
\item $b$: los ocho nodos vecinos del conductor interior, como $(0.2,0.1)$ y $(0.4,0.2)$.
\end{itemize}
b) Nodo $(0.1,0.1)$: sus vecinos son dos nodos del exterior (110 V) y dos nodos de tipo $b$: $4a=110+110+b+b$.

Nodo $(0.2,0.1)$: sus vecinos son un nodo del exterior (abajo, 110 V), uno de tipo $a$ (a la izquierda), uno de tipo $b$ (a la derecha, $(0.3,0.1)$) y uno del conductor interior (arriba, 0 V): $4b=110+a+b+0$.
\[
\begin{aligned}4a-2b&=220\\ -a+3b&=110\end{aligned}\qquad\Longrightarrow\qquad a=88\ \text{V},\quad b=66\ \text{V}.
\]
Entonces $V(0.1,0.4)=88$ V, $V(0.2,0.1)=66$ V y $V(0.4,0.2)=66$ V, igual que la respuesta del libro. Resolver el sistema completo de 12 ecuaciones da los mismos valores.
""")

# 12. Chapra ejemplo 29.3: borde inferior aislado con Liebmann
T12 = placa(4, 4, 0, 100, 75, 50)
nodos12 = [(i, j) for j in range(0, 4) for i in range(1, 4)]
M12 = Malla(4, 4, nodos12, regla5, T12)
L12, it12, ea12, H12 = M12.liebmann(1.5, es=1, guardar=1)
D12 = M12.directa()
ej("Chapra ej. 29.3",
r"""
La """ + FIG294 + r""" tiene el borde superior a 100~°C, el izquierdo a 75~°C, el derecho a 50~°C y el borde inferior \emph{aislado}.

a) Deduzca la ecuación de un nodo $(i,0)$ del borde aislado con un nodo imaginario $T_{i,-1}$. Tome las esquinas inferiores iguales a los bordes laterales ($T_{00}=75$, $T_{40}=50$).

b) Haga a mano la primera iteración del método de Liebmann con $\lambda=1.5$, partiendo de cero y recorriendo las filas de abajo hacia arriba ($j=0,1,2,3$).

c) Continúe (con Python) hasta $\varepsilon_s=1$~\% y compare con la solución directa del sistema de $12\times12$.
""", CH + "ejemplo 29.3, pp. 669--670 (se agregó la solución con Liebmann).",
r"""
a) En $j=0$: $T_{i+1,0}+T_{i-1,0}+T_{i,1}+T_{i,-1}-4T_{i,0}=0$. Como $\partial T/\partial y=0$, $\dfrac{T_{i,1}-T_{i,-1}}{2\Delta y}=0\Rightarrow T_{i,-1}=T_{i,1}$:
\[
T_{i+1,0}+T_{i-1,0}+2T_{i,1}-4T_{i,0}=0 .
\]
b) Primera iteración (los valores nuevos se usan de inmediato):""" + tabla_malla(H12[0][0], [1, 2, 3], [0, 1, 2, 3], d=4) + r"""
Por ejemplo, $T_{10}=1.5\cdot\dfrac{0+75+2(0)}{4}=28.125$ y $T_{20}=1.5\cdot\dfrac{0+28.125+0}{4}=""" + num(H12[0][0][2, 0], 4) + r"""$.

c) Liebmann termina en la iteración """ + str(it12) + r""" (error máximo """ + num(ea12, 3) + r"""~\%). Solución directa:""" + tabla_malla(D12, [1, 2, 3], [0, 1, 2, 3], d=2) + r"""
Diferencia máxima con Liebmann: """ + num(np.abs(L12 - D12).max(), 3) + r"""~°C. La placa queda más caliente que con el borde inferior a 0~°C, porque el calor ya no sale por abajo: todo el que entra por los bordes superior e izquierdo sale por el derecho.
""")
assert all(f[2] < 0 for f in filas8)

# ================================================================== AVANZADO
# 13. Chapra 29.7: dos esquinas redondeadas
T13 = placa(4, 4, 50, 100, 50, 100)
T13[0, 4] = 100; T13[4, 0] = 100  # esquinas (no intervienen)
def regla13(T, i, j):
    if (i, j) == (1, 1):   # arco inferior izquierdo: α1 = β1 = 0.732
        return (c1 * T[0, 1] + c2 * T[2, 1] + c1 * T[1, 0] + c2 * T[1, 2]) / (2 * (c1 + c2))
    if (i, j) == (3, 3):   # arco superior derecho: α2 = β2 = 0.732
        return (c2 * T[2, 3] + c1 * T[4, 3] + c2 * T[3, 2] + c1 * T[3, 4]) / (2 * (c1 + c2))
    return regla_laplace(T, i, j)
M13 = Malla(4, 4, interiores(4, 4), regla13, T13)
S13 = M13.directa()
assert np.allclose(S13[1:4, 1:4], S13[1:4, 1:4].T)
for i in range(1, 4):
    for j in range(1, 4):
        cerca(S13[i, j] + S13[4 - j, 4 - i], 150, 1e-9)
S13r = Malla(4, 4, interiores(4, 4), regla_laplace, T13).directa()
k13 = 4 * c1 / (2 * (c1 + c2)); k13b = 4 * c2 / (2 * (c1 + c2))
ej("Chapra 29.7",
r"""
La placa de la figura 29.4 de Chapra y Canale ($3\times3$ nodos interiores, $\Delta x=\Delta y=10$ cm) tiene redondeadas \emph{dos} esquinas, la inferior izquierda y la superior derecha, con la misma forma que en el ejemplo 29.4: el nodo $(1,1)$ está a $0.732\,\Delta x$ del arco por la izquierda y por abajo, y el nodo $(3,3)$ está a $0.732\,\Delta x$ del arco por la derecha y por arriba. Todas las temperaturas de los bordes superior y derecho (incluido su arco) están fijas en 100~°C, y las de los bordes inferior e izquierdo (incluido su arco) en 50~°C. Use la ecuación para fronteras irregulares
\[
\frac{2}{\Delta x^2}\left[\frac{T_{i-1,j}-T_{i,j}}{\alpha_1(\alpha_1+\alpha_2)}+\frac{T_{i+1,j}-T_{i,j}}{\alpha_2(\alpha_1+\alpha_2)}\right]
+\frac{2}{\Delta y^2}\left[\frac{T_{i,j-1}-T_{i,j}}{\beta_1(\beta_1+\beta_2)}+\frac{T_{i,j+1}-T_{i,j}}{\beta_2(\beta_1+\beta_2)}\right]=0 .
\]
a) Escriba las ecuaciones de los nodos $(1,1)$ y $(3,3)$. ¿Qué valen $\alpha_1,\alpha_2,\beta_1,\beta_2$ en cada uno?

b) Resuelva el sistema de $9\times9$.

c) Use la simetría de la placa para verificar el resultado, y compare con la placa de esquinas rectas.
""", CH + "problema 29.7, p. 676 (ejemplo 29.4, pp. 671--672).",
r"""
a) Nodo $(1,1)$: $\alpha_1=\beta_1=0.732$ (lado del arco), $\alpha_2=\beta_2=1$. Nodo $(3,3)$: $\alpha_1=\beta_1=1$, $\alpha_2=\beta_2=0.732$. Con $\dfrac1{0.732(1.732)}=""" + num(c1, 5) + r"$ y $\dfrac1{1.732}=" + num(c2, 5) + r"""$, y multiplicando para que el coeficiente del nodo central sea $-4$:
\[
\begin{aligned}
-4T_{11}+""" + num(k13b, 4) + r"T_{21}+" + num(k13b, 4) + r"T_{12}&=-" + num(k13, 4) + r"(T_{01}+T_{10})=-" + num(k13 * 100, 2) + r"""\\
""" + num(k13b, 4) + r"T_{23}+" + num(k13b, 4) + r"T_{32}-4T_{33}&=-" + num(k13, 4) + r"(T_{43}+T_{34})=-" + num(k13 * 200, 2) + r"""
\end{aligned}
\]
Los demás nodos usan la ecuación de cinco puntos.

b)""" + tabla_malla(S13, [1, 2, 3], [1, 2, 3], d=3) + r"""
c) Las condiciones son simétricas respecto a la diagonal principal (al intercambiar $x$ con $y$ se intercambian los bordes con el mismo valor), así que $T_{ij}=T_{ji}$. Además, al reflejar respecto a la otra diagonal y cambiar $T$ por $150-T$, el problema no cambia: $T_{ij}+T_{4-j,4-i}=150$, de donde $T_{22}=75$, $T_{11}+T_{33}=150$ y $T_{21}+T_{32}=150$. La solución cumple las dos propiedades.

Con esquinas rectas:""" + tabla_malla(S13r, [1, 2, 3], [1, 2, 3], d=3) + r"""
Los arcos acercan el borde a los nodos $(1,1)$ y $(3,3)$, que se aproximan más a 50 y a 100~°C respectivamente.
""")

# 14. Chapra 29.6: flujo de 2 cal/(cm2 s) hacia abajo en el borde inferior
G14 = 2 / 0.49   # dT/dy en el borde inferior (q_y = -k' dT/dy = -2)
def regla14(T, i, j):
    if j == 0:
        return (T[i + 1, 0] + T[i - 1, 0] + 2 * T[i, 1] - 2 * 10 * G14) / 4
    return regla_laplace(T, i, j)
M14 = Malla(4, 4, nodos12, regla14, placa(4, 4, 0, 100, 75, 50))
L14, it14, ea14, H14 = M14.liebmann(1.5, es=1)
D14 = M14.directa()
f14 = [(f"({i},{j})",) + flujos(D14, i, j, 10, 10, 0.49) for (i, j) in [(1, 1), (2, 2), (3, 3)]]
qy_borde = [-0.49 * ((D14[i, 1] - 20 * G14) - D14[i, 1]) / 20 for i in (1, 2, 3)]
ej("Chapra 29.6",
r"""
La """ + FIG294 + r""" tiene el borde superior a 100~°C, el izquierdo a 75~°C y el derecho a 50~°C. En el borde inferior no se conoce la temperatura sino el flujo: sale calor hacia abajo con $q_y=-2$ cal/(cm$^2\cdot$s). La placa es de aluminio, $k'=0.49$ cal/(s$\cdot$cm$\cdot$°C).

a) Con la ley de Fourier, $q_y=-k'\,\partial T/\partial y$, calcule $\partial T/\partial y$ en el borde inferior y deduzca la ecuación de un nodo $(i,0)$ con un nodo imaginario. Tome $T_{00}=75$ y $T_{40}=50$.

b) Resuelva con el método de Liebmann ($\lambda=1.5$, $\varepsilon_s=1$~\%) y compare con la solución directa.

c) Calcule el flujo en los nodos $(1,1)$, $(2,2)$ y $(3,3)$ y compruebe que en el borde inferior $q_y=-2$.
""", CH + "problema 29.6, p. 676 (repetición de los ejemplos 29.1 y 29.3, pp. 666--670).",
r"""
a) $\dfrac{\partial T}{\partial y}=-\dfrac{q_y}{k'}=\dfrac{2}{0.49}=""" + num(G14, 4) + r"""$~°C/cm. Con la diferencia centrada, $\dfrac{T_{i,1}-T_{i,-1}}{2\Delta y}=\dfrac{\partial T}{\partial y}$, así que $T_{i,-1}=T_{i,1}-2\Delta y\,\dfrac{\partial T}{\partial y}=T_{i,1}-""" + num(20 * G14, 4) + r"""$, y la ecuación del nodo es
\[
T_{i+1,0}+T_{i-1,0}+2T_{i,1}-2\Delta y\frac{\partial T}{\partial y}-4T_{i,0}=0\quad\Longrightarrow\quad
T_{i,0}=\frac{T_{i+1,0}+T_{i-1,0}+2T_{i,1}-""" + num(20 * G14, 4) + r"""}{4}.
\]
b) Liebmann termina en la iteración """ + str(it14) + r""" (error máximo """ + num(ea14, 3) + r"""~\%):""" + tabla_malla(L14, [1, 2, 3], [0, 1, 2, 3], d=2) + r"""Solución directa:""" + tabla_malla(D14, [1, 2, 3], [0, 1, 2, 3], d=2) + r"""
c) Flujos en cal/(cm$^2\cdot$s):""" + tabla([(r"\text{Nodo}", [f[0] for f in f14]), ("q_x", [f[1] for f in f14]), ("q_y", [f[2] for f in f14]),
                                             ("q_n", [f[3] for f in f14]), (r"\theta\ (^\circ)", [num(f[4], 1) for f in f14])], d=4) + r"""
En el borde, con el nodo imaginario, $q_y=-k'\dfrac{T_{i,1}-T_{i,-1}}{2\Delta y}=-0.49\cdot""" + num(G14, 4) + r"""=-2$ en los tres nodos, como se impuso. La placa queda más fría que con el borde aislado (ejemplo 29.3), porque ahora el calor sale también por abajo.
""")

# 15. Burden 12.1 ej. 3b: h distinto de k
f15 = lambda x, y: -(np.cos(x + y) + np.cos(x - y)); g15 = lambda x, y: np.cos(x) * np.cos(y)
h15, k15 = np.pi / 5, np.pi / 10; lam15 = (h15 / k15) ** 2
x15 = h15 * np.arange(6); y15 = k15 * np.arange(6)
T15 = np.zeros((6, 6))
for i in range(6):
    T15[i, 0] = g15(x15[i], 0); T15[i, 5] = g15(x15[i], np.pi / 2)
for j in range(6):
    T15[0, j] = g15(0, y15[j]); T15[5, j] = g15(np.pi, y15[j])
F15 = np.array([[f15(x, y) for y in y15] for x in x15])
reg15 = lambda T, i, j: (T[i + 1, j] + T[i - 1, j] + lam15 * (T[i, j + 1] + T[i, j - 1]) - h15 ** 2 * F15[i, j]) / (2 * (lam15 + 1))
S15 = Malla(5, 5, interiores(5, 5), reg15, T15).directa()
E15 = np.array([[g15(x, y) for y in y15] for x in x15])
_, _, wb15, itb15 = burden_poisson(0, np.pi, 0, np.pi / 2, 5, 5, f15, g15, tol=1e-6)
assert itb15 == 29 and abs(wb15[2, 1] - 0.2951855) < 5e-8 and abs(wb15[4, 3] + 0.4785169) < 5e-8
pts15 = [(2, 1), (2, 3), (4, 1), (4, 3)]
ej("Burden 12.1 ej. 3b",
r"""
Aproxime la solución de
\[
\frac{\partial^2u}{\partial x^2}+\frac{\partial^2u}{\partial y^2}=-\left[\cos(x+y)+\cos(x-y)\right],\qquad 0<x<\pi,\quad 0<y<\frac\pi2,
\]
con $u(0,y)=\cos y$, $u(\pi,y)=-\cos y$, $u(x,0)=\cos x$ y $u(x,\pi/2)=0$, usando $h=\pi/5$ en $x$ y $k=\pi/10$ en $y$.

a) Como $h\neq k$, deduzca la ecuación en diferencias de un nodo interior a partir de las diferencias centradas de $u_{xx}$ y $u_{yy}$.

b) Escriba la ecuación del nodo $(1,1)$ con números.

c) Resuelva el sistema (16 incógnitas) con Python y compare con la solución exacta $u=\cos x\cos y$ en $(x_2,y_1)$, $(x_2,y_3)$, $(x_4,y_1)$ y $(x_4,y_3)$.
""", BU + "ejercicio 3b del conjunto 12.1, p. 724 (ecuación 12.4, p. 717).",
r"""
a) Al sustituir las diferencias centradas y multiplicar por $h^2$:
\[
\frac{w_{i+1,j}-2w_{ij}+w_{i-1,j}}{h^2}+\frac{w_{i,j+1}-2w_{ij}+w_{i,j-1}}{k^2}=f_{ij},
\]
\[
2\left[\left(\frac hk\right)^2+1\right]w_{ij}-(w_{i+1,j}+w_{i-1,j})-\left(\frac hk\right)^2(w_{i,j+1}+w_{i,j-1})=-h^2f_{ij}.
\]
Aquí $(h/k)^2=4$: \ $10w_{ij}-(w_{i+1,j}+w_{i-1,j})-4(w_{i,j+1}+w_{i,j-1})=-h^2f_{ij}$, con $h^2=""" + num(h15 ** 2, 6) + r"""$. Los vecinos en $y$ pesan cuatro veces más porque están más cerca.

b) Nodo $(1,1)$, $(x,y)=(\pi/5,\pi/10)$: $f_{11}=""" + num(F15[1, 1], 6) + r"""$; vecinos de borde $u(0,\pi/10)=""" + num(T15[0, 1], 6) + r"$ y $u(\pi/5,0)=" + num(T15[1, 0], 6) + r"""$:
\[
10w_{11}-w_{21}-4w_{12}=""" + num(T15[0, 1], 6) + "+4(" + num(T15[1, 0], 6) + ")-(" + num(h15 ** 2, 6) + ")(" + num(F15[1, 1], 6) + ")=" + num(T15[0, 1] + 4 * T15[1, 0] - h15 ** 2 * F15[1, 1], 6) + r""".
\]
c)""" + tabla([("(i,j)", [f"({i},{j})" for i, j in pts15]), ("w_{ij}", [S15[p] for p in pts15]), (r"u\ \text{exacta}", [E15[p] for p in pts15]),
               (r"|u-w|", [sig(abs(S15[p] - E15[p]), 3) for p in pts15])], d=6) + r"""
Los errores son del orden de $10^{-3}$, coherentes con un error $O(h^2+k^2)$ y $h=\pi/5\approx0.63$. El libro, con Gauss-Seidel y tolerancia $10^{-6}$, da $w_{21}=0.2951855$ (29 iteraciones); la solución directa difiere en menos de $10^{-6}$.
""")

# 16. Error de truncamiento del esquema de cinco puntos
g16 = lambda x, y: np.exp(x * y); f16 = lambda x, y: (x * x + y * y) * np.exp(x * y)
def poisson_directo(a, b, c, d, n, m, f, g):
    h = (b - a) / n; k = (d - c) / m; lam = (h / k) ** 2
    x = a + h * np.arange(n + 1); y = c + k * np.arange(m + 1)
    T = np.zeros((n + 1, m + 1))
    for i in range(n + 1):
        T[i, 0] = g(x[i], y[0]); T[i, m] = g(x[i], y[m])
    for j in range(m + 1):
        T[0, j] = g(x[0], y[j]); T[n, j] = g(x[n], y[j])
    F = np.array([[f(xx, yy) for yy in y] for xx in x])
    reg = lambda T, i, j: (T[i + 1, j] + T[i - 1, j] + lam * (T[i, j + 1] + T[i, j - 1]) - h * h * F[i, j]) / (2 * (lam + 1))
    return x, y, Malla(n, m, interiores(n, m), reg, T).directa()
e16 = []
for n, m in [(10, 10), (20, 20), (40, 40)]:
    x, y, W = poisson_directo(0, 2, 0, 1, n, m, f16, g16)
    i = round(0.8 / (2 / n)); j = round(0.3 / (1 / m))
    e16.append(abs(W[i, j] - g16(0.8, 0.3)))
r16 = [e16[0] / e16[1], e16[1] / e16[2]]
assert 3.5 < r16[0] < 4.5 and 3.5 < r16[1] < 4.5
ej("Burden 12.1 error de truncamiento",
r"""
Las diferencias centradas que forman la ecuación de cinco puntos son
\[
\frac{\partial^2u}{\partial x^2}(x_i,y_j)=\frac{u_{i+1,j}-2u_{ij}+u_{i-1,j}}{h^2}-\frac{h^2}{12}\frac{\partial^4u}{\partial x^4}(\xi_i,y_j),
\]
\[
\frac{\partial^2u}{\partial y^2}(x_i,y_j)=\frac{u_{i,j+1}-2u_{ij}+u_{i,j-1}}{k^2}-\frac{k^2}{12}\frac{\partial^4u}{\partial y^4}(x_i,\eta_j).
\]
a) Escriba el error de truncamiento local del esquema para $\nabla^2u=f$ y explique por qué es $O(h^2+k^2)$.

b) En los problemas con solución exacta $u=(x-y)^2$ y $u=xy$ el esquema reproduce la solución exacta en los nodos, sin importar $h$ y $k$. Explíquelo.

c) Para $\nabla^2u=(x^2+y^2)e^{xy}$ en $0<x<2$, $0<y<1$, con $u=e^{xy}$ en el borde, la aproximación ya no es exacta. Resuelva con Python con $(h,k)=(0.2,\,0.1)$, $(0.1,\,0.05)$ y $(0.05,\,0.025)$ y calcule el error en $(0.8,\,0.3)$. ¿En qué factor disminuye el error cada vez que se dividen $h$ y $k$ entre 2?
""", BU + "ecuaciones 12.2 y 12.3, p. 716, y ejercicios 1 y 3 (a y c) del conjunto 12.1, pp. 723--724 (el inciso c se agregó).",
r"""
a) Al sustituir las fórmulas en $\nabla^2u=f$, la solución exacta cumple la ecuación en diferencias salvo por
\[
\tau_{ij}=-\frac{h^2}{12}\frac{\partial^4u}{\partial x^4}(\xi_i,y_j)-\frac{k^2}{12}\frac{\partial^4u}{\partial y^4}(x_i,\eta_j),
\]
que tiende a cero como $h^2+k^2$ si las cuartas derivadas están acotadas: el esquema es de segundo orden en cada dirección.

b) Para $u=(x-y)^2$ y $u=xy$ las cuartas derivadas $u_{xxxx}$ y $u_{yyyy}$ son cero, así que $\tau_{ij}=0$: la solución exacta satisface exactamente las ecuaciones en diferencias y, como el sistema tiene solución única, $w_{ij}=u(x_i,y_j)$. Por eso las respuestas del libro para esos problemas solo difieren de la exacta por la tolerancia de Gauss-Seidel.

c) Con la solución directa:
\[
\begin{array}{ccc}(h,k) & |u-w|\ \text{en}\ (0.8,0.3) & \text{cociente}\\ \hline
(0.2,\,0.1) & """ + sig(e16[0], 3) + r""" & \\
(0.1,\,0.05) & """ + sig(e16[1], 3) + " & " + num(r16[0], 2) + r"""\\
(0.05,\,0.025) & """ + sig(e16[2], 3) + " & " + num(r16[1], 2) + r"""
\end{array}
\]
El error se divide aproximadamente entre 4 cada vez que se dividen $h$ y $k$ entre 2: es el comportamiento $O(h^2+k^2)$. (El sistema pasa de 81 a 1521 incógnitas: mejorar la exactitud cuesta caro.)
""")

# 17. Chapra 29.8: placa con dos bordes aislados
T17 = np.zeros((5, 5))
for i in range(5):
    T17[i, 4] = 25 * i
for j in range(5):
    T17[4, j] = 25 * j
nodos17 = [(i, j) for j in range(0, 4) for i in range(0, 4)]
def val17(T, i, j):  # valor con nodos imaginarios en los bordes aislados (izquierdo y de abajo)
    return T[abs(i), abs(j)]
def regla17(T, i, j):
    return (val17(T, i + 1, j) + val17(T, i - 1, j) + val17(T, i, j + 1) + val17(T, i, j - 1)) / 4
M17 = Malla(4, 4, nodos17, regla17, T17)
S17 = M17.directa()
def flujo17(T, i, j):
    qx = -0.49 * (val17(T, i + 1, j) - val17(T, i - 1, j)) / 20; qy = -0.49 * (val17(T, i, j + 1) - val17(T, i, j - 1)) / 20
    return qx, qy, math.hypot(qx, qy), math.degrees(math.atan2(qy, qx)) % 360
f17 = [(f"({i},{j})",) + flujo17(S17, i, j) for (i, j) in [(0, 0), (1, 1), (2, 2), (3, 3), (0, 3), (3, 0)]]
assert np.allclose(S17[:4, :4], S17[:4, :4].T)
ej("Chapra 29.8",
r"""
Una placa de aluminio de $40\times40$ cm ($k'=0.49$ cal/(s$\cdot$cm$\cdot$°C)) se discretiza con $\Delta x=\Delta y=10$ cm. Los bordes izquierdo e inferior están aislados. En el borde superior la temperatura sube linealmente de 0 a 100~°C de izquierda a derecha (0, 25, 50, 75 y 100~°C en $i=0,\dots,4$), y en el borde derecho sube de 0~°C abajo a 100~°C arriba (0, 25, 50, 75 y 100~°C en $j=0,\dots,4$).

a) ¿Cuántas incógnitas hay? Escriba la ecuación de un nodo del borde izquierdo, de uno del borde inferior y de la esquina $(0,0)$, donde se cruzan los dos bordes aislados.

b) Resuelva el sistema y dé las temperaturas.

c) Calcule los flujos de calor en los nodos $(0,0)$, $(1,1)$, $(2,2)$, $(3,3)$, $(0,3)$ y $(3,0)$, y describa cómo circula el calor.
""", CH + "problema 29.8, p. 676 (figura P29.8; parámetros de los ejemplos 29.1 a 29.3).",
r"""
a) Son incógnitas los nodos con $i=0,\dots,3$ y $j=0,\dots,3$: 16. En un borde aislado el nodo imaginario es igual a su reflejo ($T_{-1,j}=T_{1,j}$, $T_{i,-1}=T_{i,1}$):
\[
\begin{aligned}
\text{borde izquierdo }(0,j):&\quad 2T_{1,j}+T_{0,j+1}+T_{0,j-1}-4T_{0,j}=0\\
\text{borde inferior }(i,0):&\quad T_{i+1,0}+T_{i-1,0}+2T_{i,1}-4T_{i,0}=0\\
\text{esquina }(0,0):&\quad 2T_{1,0}+2T_{0,1}-4T_{00}=0
\end{aligned}
\]
b)""" + tabla_malla(S17, [0, 1, 2, 3], [0, 1, 2, 3], d=3) + r"""
Las temperaturas son simétricas ($T_{ij}=T_{ji}$), porque las condiciones lo son respecto a la diagonal.

c) Flujos en cal/(cm$^2\cdot$s) (en los bordes aislados se usa el nodo imaginario):""" + tabla([(r"\text{Nodo}", [f[0] for f in f17]), ("q_x", [f[1] for f in f17]), ("q_y", [f[2] for f in f17]),
                                                                                               ("q_n", [f[3] for f in f17]), (r"\theta\ (^\circ)", [num(f[4], 1) if f[3] > 1e-12 else r"\text{--}" for f in f17])], d=4) + r"""
El calor entra por la parte caliente de los bordes superior y derecho (cerca de la esquina de 100~°C), recorre la placa y sale por la parte fría de esos mismos bordes (cerca de las esquinas de 0~°C). En los bordes aislados el flujo es paralelo al borde ($q_x=0$ en el izquierdo y $q_y=0$ en el inferior) y en la esquina $(0,0)$ es cero.
""")

# ================================================================== CÓDIGO
os.makedirs(CARPETA, exist_ok=True)
def programa(nombre, texto):
    with open(f"{CARPETA}/{nombre}", "w") as f:
        f.write(texto.lstrip())
    return ejecutar(CARPETA, nombre)

LIEBPY = r'''
def liebmann(T, lam=1.0, es=1.0, imax=500):
    """Método de Liebmann (Gauss-Seidel con sobrerrelajación) para la
    ecuación de Laplace en una placa rectangular con bordes de Dirichlet
    (Chapra, ecs. 29.11 a 29.13). T: matriz con T[i, j] (i en x, j en y);
    sus bordes traen las temperaturas fijas y el interior, la estimación
    inicial. Recorre por filas de abajo hacia arriba.
    Devuelve la matriz, el número de iteraciones y el error máximo (%)."""
    if not 1 <= lam < 2:
        raise ValueError("el factor de relajación debe cumplir 1 <= lam < 2")
    T = np.array(T, dtype=float)
    nx, ny = T.shape[0] - 1, T.shape[1] - 1
    for it in range(1, imax + 1):
        ea_max = 0.0
        for j in range(1, ny):
            for i in range(1, nx):
                viejo = T[i, j]
                nuevo = (T[i + 1, j] + T[i - 1, j] + T[i, j + 1] + T[i, j - 1]) / 4
                nuevo = lam * nuevo + (1 - lam) * viejo
                T[i, j] = nuevo
                if nuevo != 0:
                    ea_max = max(ea_max, abs((nuevo - viejo) / nuevo) * 100)
        if ea_max < es:
            return T, it, ea_max
    raise RuntimeError("no convergió en imax iteraciones")


def flujos(T, dx, dy, kp):
    """Flujos en los nodos interiores con diferencias centradas
    (Chapra, ecs. 29.14 a 29.18). Devuelve qx, qy, qn y el ángulo
    en grados (0 a 360)."""
    qx = -kp * (T[2:, 1:-1] - T[:-2, 1:-1]) / (2 * dx)
    qy = -kp * (T[1:-1, 2:] - T[1:-1, :-2]) / (2 * dy)
    qn = np.hypot(qx, qy)
    theta = np.degrees(np.arctan2(qy, qx)) % 360
    return qx, qy, qn, theta


def placa(n, abajo, arriba, izq, der):
    """Placa con n x n nodos interiores y temperaturas fijas en los bordes."""
    T = np.zeros((n + 2, n + 2))
    T[:, 0], T[:, -1], T[0, :], T[-1, :] = abajo, arriba, izq, der
    return T


def imprimir(T, d=2):
    """Imprime la placa con la fila superior arriba (solo los nodos interiores)."""
    for j in range(T.shape[1] - 2, 0, -1):
        print("  ".join(f"{T[i, j]:8.{d}f}" for i in range(1, T.shape[0] - 1)))
'''

# 18. Chapra 29.13 y 29.14
out18 = programa("U7-liebmann.py", r'''
# Método de Liebmann y flujos de calor (Chapra, problemas 29.13 y 29.14)
import numpy as np
''' + LIEBPY + r'''

# Prueba: ejemplos 29.1 y 29.2 (bordes 100, 0, 75 y 50 °C; lambda = 1.5; es = 1 %)
T, it, ea = liebmann(placa(3, 0, 100, 75, 50), lam=1.5, es=1)
print(f"Ejemplo 29.1: {it} iteraciones, error máximo {ea:.2f} %")
imprimir(T, 5)
qx, qy, qn, th = flujos(T, 10, 10, 0.49)
print(f"Ejemplo 29.2, nodo (1,1): qx = {qx[0, 0]:.3f}  qy = {qy[0, 0]:.3f}  "
      f"qn = {qn[0, 0]:.3f}  theta = {th[0, 0]:.2f} grados")

# Problemas 29.2 y 29.3: borde superior 120 °C, izquierdo 60 °C; lambda = 1.2
T, it, ea = liebmann(placa(3, 0, 120, 60, 50), lam=1.2, es=1)
print(f"\nProblema 29.2: {it} iteraciones, error máximo {ea:.2f} %")
imprimir(T, 4)
qx, qy, qn, th = flujos(T, 10, 10, 0.49)
print("Problema 29.3: qn (cal/cm2/s) y theta (grados)")
for j in range(2, -1, -1):
    print("  ".join(f"{qn[i, j]:6.3f} ({th[i, j]:5.1f})" for i in range(3)))
''')
assert "9 iteraciones, error máximo 0.71" in out18 and "qx = 1.022  qy = -1.549  qn = 1.855" in out18 and f"Problema 29.2: {it4} iteraciones" in out18
ej("Chapra 29.13 y 29.14",
r"""
Escriba en Python un programa para el método de Liebmann en una placa rectangular con temperaturas fijas en los bordes (condiciones de Dirichlet) que calcule la temperatura y el flujo de calor ($q_x$, $q_y$, $q_n$ y $\theta$) en los nodos interiores. Debe recibir el factor de relajación $\lambda$ y la tolerancia $\varepsilon_s$, validar $1\le\lambda<2$ y detenerse con un mensaje si no converge.

a) Pruébelo duplicando los ejemplos 29.1 y 29.2 de Chapra y Canale: placa de $40\times40$ cm con $3\times3$ nodos interiores, bordes a 100~°C (arriba), 0~°C (abajo), 75~°C (izquierda) y 50~°C (derecha), $\lambda=1.5$, $\varepsilon_s=1$~\%, $k'=0.49$ cal/(s$\cdot$cm$\cdot$°C). El libro obtiene 9 iteraciones con error máximo de 0.71~\% y, en el nodo $(1,1)$, $q_x=1.022$, $q_y=-1.549$, $q_n=1.856$ y $\theta=-56.584^\circ$.

b) Úselo para resolver el caso con el borde superior a 120~°C y el izquierdo a 60~°C, con $\lambda=1.2$, y calcule los flujos.
""", CH + "problemas 29.13 y 29.14, p. 676 (ejemplos 29.1 y 29.2, pp. 666--668; problemas 29.2 y 29.3).",
codigo("U7-liebmann.py") + salida("U7-liebmann.py") + r"""
a) El programa reproduce el ejemplo 29.1 (9 iteraciones, $T_{11}=43.00061$, $T_{33}=69.71050$) y el flujo del ejemplo 29.2. El ángulo sale como $303.42^\circ$, que es la misma dirección que $-56.58^\circ$ (\texttt{arctan2} devuelve el ángulo correcto en los cuatro cuadrantes, sin tener que sumar $180^\circ$ a mano cuando $q_x<0$). El libro da $q_n=1.856$ por redondear $q_x$ y $q_y$ antes de calcularlo.

b) Con $\lambda=1.2$ se necesitan """ + str(it4) + r""" iteraciones. La función \texttt{flujos} usa operaciones con arreglos: \texttt{T[2:, 1:-1] - T[:-2, 1:-1]} es $T_{i+1,j}-T_{i-1,j}$ para todos los nodos interiores a la vez.
""")

# 19. Chapra 29.4, 29.5 y 29.15: 49 nodos interiores
out19 = programa("U7-placa-49-nodos.py", r'''
# Placa de la figura 29.4 con 49 nodos interiores
# (Chapra, problemas 29.4, 29.5 y 29.15)
import numpy as np
''' + LIEBPY + r'''

def resolver_directo(n, abajo, arriba, izq, der, aislado_abajo=False):
    """Arma y resuelve el sistema lineal de la placa (n x n nodos interiores).
    Si aislado_abajo, la fila j = 0 también es incógnita, con T[i,-1] = T[i,1]."""
    j0 = 0 if aislado_abajo else 1
    nodos = [(i, j) for j in range(j0, n + 1) for i in range(1, n + 1)]
    pos = {p: k for k, p in enumerate(nodos)}
    T = placa(n, abajo, arriba, izq, der)
    A = np.zeros((len(nodos), len(nodos))); b = np.zeros(len(nodos))
    for k, (i, j) in enumerate(nodos):
        A[k, k] = 4
        vecinos = [(i + 1, j), (i - 1, j), (i, j + 1), (i, j - 1)]
        if j == 0:          # borde aislado: el vecino imaginario es (i, 1)
            vecinos[3] = (i, 1)
        for p in vecinos:
            if p in pos:
                A[k, pos[p]] -= 1
            else:
                b[k] += T[p]
    x = np.linalg.solve(A, b)
    for k, p in enumerate(nodos):
        T[p] = x[k]
    return T

# Problema 29.4: Liebmann (lambda = 1.5, es = 1 %) y solución directa
T, it, ea = liebmann(placa(7, 0, 100, 75, 50), lam=1.5, es=1)
Td = resolver_directo(7, 0, 100, 75, 50)
print(f"Problema 29.4: Liebmann en {it} iteraciones")
print(f"Diferencia máxima con la solución directa: {np.abs(T - Td).max():.3f}")
print("Solución directa en los puntos x, y = 10, 20, 30 cm:")
for j in (6, 4, 2):
    print("  ".join(f"{Td[i, j]:7.3f}" for i in (2, 4, 6)))
T3 = resolver_directo(3, 0, 100, 75, 50)
print("Con 9 nodos (malla de 10 cm):")
for j in (3, 2, 1):
    print("  ".join(f"{T3[i, j]:7.3f}" for i in (1, 2, 3)))

# Problema 29.5: borde inferior aislado
Ta = resolver_directo(7, 0, 100, 75, 50, aislado_abajo=True)
print("\nProblema 29.5 (borde inferior aislado), x = 10, 20, 30 cm;")
print("filas y = 30, 20, 10 y 0 cm:")
for j in (6, 4, 2, 0):
    print("  ".join(f"{Ta[i, j]:7.3f}" for i in (2, 4, 6)))
''')
ej("Chapra 29.4, 29.5 y 29.15",
r"""
Repita el cálculo de la placa de $40\times40$ cm de la figura 29.4 de Chapra y Canale (bordes a 100~°C arriba, 0~°C abajo, 75~°C a la izquierda y 50~°C a la derecha) con 49 nodos interiores, es decir, con $\Delta x=\Delta y=5$ cm.

a) Resuelva con el método de Liebmann ($\lambda=1.5$, $\varepsilon_s=1$~\%) y también armando y resolviendo el sistema lineal con Python. ¿Cuántas iteraciones se necesitan? ¿Qué tan lejos queda Liebmann de la solución directa?

b) Compare las temperaturas en los puntos $x,y=10,20,30$ cm con las de la malla de 9 nodos.

c) Repita con el borde inferior aislado (en este caso la fila $j=0$ también es incógnita).
""", CH + "problemas 29.4, 29.5 y 29.15, p. 676 (ejemplos 29.1 y 29.3).",
codigo("U7-placa-49-nodos.py") + salida("U7-placa-49-nodos.py") + r"""
a) Con 49 nodos Liebmann necesita más iteraciones que con 9, y el criterio $\varepsilon_s=1$~\% lo detiene antes de llegar a la solución del sistema: con más nodos la información de los bordes tarda más iteraciones en propagarse hacia el centro, y un cambio pequeño entre iteraciones ya no garantiza un error pequeño. Conviene un $\varepsilon_s$ menor o, para mallas de este tamaño, la solución directa.

b) En los puntos comunes, los resultados de las dos mallas difieren en algunas décimas de grado: la malla de 10 cm ya da una buena idea de la distribución, y la de 5 cm la corrige ligeramente (el error de discretización es $O(\Delta x^2)$, así que al dividir $\Delta x$ entre 2 se espera reducirlo a la cuarta parte).

c) Con el borde inferior aislado la placa queda mucho más caliente; en $y=0$ las temperaturas ya no son cero, y los valores en los puntos comunes son cercanos a los del ejemplo 29.3 del libro (malla de 10 cm: 72.81, 68.31 y 60.57~°C en la fila de 10 cm).
""")

# 20. Burden 12.1 ej. 3 con el algoritmo 12.1
out20 = programa("U7-poisson-burden.py", r'''
# Algoritmo 12.1 de Burden y Faires (diferencias finitas para la ecuación de Poisson,
# resuelta con Gauss-Seidel). Ejercicio 3 del conjunto 12.1.
import numpy as np


def poisson_gs(a, b, c, d, n, m, f, g, tol=1e-6, N=1000):
    """Resuelve u_xx + u_yy = f en [a,b]x[c,d] con u = g en el borde.
    n subintervalos en x, m en y. Gauss-Seidel recorriendo las filas de
    arriba hacia abajo; para cuando el mayor cambio entre iteraciones
    es <= tol."""
    h, k = (b - a) / n, (d - c) / m
    x = a + h * np.arange(n + 1)
    y = c + k * np.arange(m + 1)
    lam = (h / k) ** 2
    mu = 2 * (1 + lam)
    w = np.zeros((n + 1, m + 1))
    for i in range(n + 1):
        w[i, 0], w[i, m] = g(x[i], y[0]), g(x[i], y[m])
    for j in range(m + 1):
        w[0, j], w[n, j] = g(x[0], y[j]), g(x[n], y[j])
    for it in range(1, N + 1):
        norma = 0.0
        for j in range(m - 1, 0, -1):
            for i in range(1, n):
                z = (-h**2 * f(x[i], y[j]) + w[i + 1, j] + w[i - 1, j]
                     + lam * (w[i, j + 1] + w[i, j - 1])) / mu
                norma = max(norma, abs(z - w[i, j]))
                w[i, j] = z
        if norma <= tol:
            return x, y, w, it
    raise RuntimeError("se excedió el número máximo de iteraciones")


casos = {
    "a": (0, 1, 0, 1, 5, 5, lambda x, y: 0.0, lambda x, y: x * y, [(2, 2), (4, 4)]),
    "b": (0, np.pi, 0, np.pi / 2, 5, 5, lambda x, y: -(np.cos(x + y) + np.cos(x - y)),
          lambda x, y: np.cos(x) * np.cos(y), [(2, 1), (4, 3)]),
    "c": (0, 2, 0, 1, 10, 10, lambda x, y: (x * x + y * y) * np.exp(x * y),
          lambda x, y: np.exp(x * y), [(4, 3), (8, 7)]),
    "d": (1, 2, 1, 2, 10, 10, lambda x, y: x / y + y / x,
          lambda x, y: x * y * np.log(x * y), [(2, 2), (8, 8)]),
}
for nombre, (a, b, c, d, n, m, f, g, puntos) in casos.items():
    x, y, w, it = poisson_gs(a, b, c, d, n, m, f, g)
    print(f"{nombre}) {it} iteraciones")
    for i, j in puntos:
        u = g(x[i], y[j])
        print(f"  ({x[i]:.4f}, {y[j]:.4f})  w = {w[i, j]:.7f}  u = {u:.7f}"
              f"  |u-w| = {abs(u - w[i, j]):.1e}")
''')
for s in ["a) 30 iteraciones", "b) 29 iteraciones", "c) 126 iteraciones", "d) 127 iteraciones", "0.1599988", "1.2714468", "3.8088995"]:
    assert s in out20, s
ej("Burden 12.1 ej. 3 (algoritmo 12.1)",
r"""
Programe en Python el algoritmo de diferencias finitas para la ecuación de Poisson $u_{xx}+u_{yy}=f(x,y)$ en un rectángulo $[a,b]\times[c,d]$ con $u=g$ en el borde, resolviendo el sistema con Gauss-Seidel: $n$ subintervalos en $x$ ($h=(b-a)/n$), $m$ en $y$ ($k=(d-c)/m$), y la ecuación de cada nodo despejada como
\[
w_{ij}=\frac{-h^2f_{ij}+w_{i+1,j}+w_{i-1,j}+\lambda\,(w_{i,j+1}+w_{i,j-1})}{2(1+\lambda)},\qquad \lambda=\frac{h^2}{k^2}.
\]
Recorra las filas de arriba hacia abajo y deténgase cuando el mayor cambio entre dos iteraciones sea menor o igual que $10^{-6}$. Úselo en los cuatro problemas y compare con la solución exacta:

a) $\nabla^2u=0$ en $(0,1)^2$, $u=xy$ en el borde, $h=k=0.2$.

b) $\nabla^2u=-[\cos(x+y)+\cos(x-y)]$ en $(0,\pi)\times(0,\pi/2)$, $u=\cos x\cos y$ en el borde, $h=\pi/5$, $k=\pi/10$.

c) $\nabla^2u=(x^2+y^2)e^{xy}$ en $(0,2)\times(0,1)$, $u=e^{xy}$ en el borde, $h=0.2$, $k=0.1$.

d) $\nabla^2u=x/y+y/x$ en $(1,2)^2$, $u=xy\ln(xy)$ en el borde, $h=k=0.1$.
""", BU + "ejercicio 3 del conjunto 12.1, p. 724 (algoritmo 12.1, pp. 719--720; se fijó la tolerancia).",
codigo("U7-poisson-burden.py") + salida("U7-poisson-burden.py") + r"""
Con la tolerancia $10^{-6}$ se obtienen exactamente los números de iteraciones (30, 29, 126 y 127) y los valores que da el libro en sus respuestas. En a) el error es solo el de la tolerancia de Gauss-Seidel, porque la solución $xy$ hace cero el error de truncamiento. En b), c) y d) el error es de discretización, $O(h^2+k^2)$: es mayor en b), donde $h=\pi/5$ es grande. Los casos c) y d) necesitan cuatro veces más iteraciones porque tienen 81 incógnitas en vez de 16: Gauss-Seidel converge más despacio cuanto más fina es la malla.
""")

# 21. Burden 12.1 ej. 5 y 6: SOR con ω óptimo
out21 = programa("U7-sor-optimo.py", r'''
# SOR con el factor de relajación óptimo para la ecuación de Poisson
# (Burden y Faires, ejercicios 5 y 6 del conjunto 12.1)
import numpy as np


def poisson_sor(a, b, c, d, n, m, f, g, w_rel=1.0, tol=1e-6, N=5000):
    """Algoritmo 12.1 con sobrerrelajación: w_nuevo = (1-w)w_viejo + w z."""
    h, k = (b - a) / n, (d - c) / m
    x, y = a + h * np.arange(n + 1), c + k * np.arange(m + 1)
    lam = (h / k) ** 2
    w = np.zeros((n + 1, m + 1))
    w[:, 0], w[:, m] = g(x, y[0]), g(x, y[m])
    w[0, :], w[n, :] = g(x[0], y), g(x[n], y)
    F = f(x[:, None], y[None, :])
    for it in range(1, N + 1):
        norma = 0.0
        for j in range(m - 1, 0, -1):
            for i in range(1, n):
                z = (-h**2 * F[i, j] + w[i + 1, j] + w[i - 1, j]
                     + lam * (w[i, j + 1] + w[i, j - 1])) / (2 * (1 + lam))
                nuevo = (1 - w_rel) * w[i, j] + w_rel * z
                norma = max(norma, abs(nuevo - w[i, j]))
                w[i, j] = nuevo
        if norma <= tol:
            return w, it
    raise RuntimeError("no convergió")


def omega_optimo(n, m, h, k):
    """Radio espectral de Jacobi (cinco puntos) y omega óptimo (teor. 7.26)."""
    lam = (h / k) ** 2
    rho = (np.cos(np.pi / n) + lam * np.cos(np.pi / m)) / (1 + lam)
    return rho, 2 / (1 + np.sqrt(1 - rho**2))


casos = {
    "a": (0, 1, 0, 1, 5, 5, lambda x, y: 0 * x * y, lambda x, y: x * y),
    "b": (0, np.pi, 0, np.pi / 2, 5, 5, lambda x, y: -(np.cos(x + y) + np.cos(x - y)),
          lambda x, y: np.cos(x) * np.cos(y)),
    "c": (0, 2, 0, 1, 10, 10, lambda x, y: (x * x + y * y) * np.exp(x * y),
          lambda x, y: np.exp(x * y)),
    "d": (1, 2, 1, 2, 10, 10, lambda x, y: x / y + y / x,
          lambda x, y: x * y * np.log(x * y)),
}
print("caso  rho_J    omega   iter. GS  iter. SOR")
for nombre, (a, b, c, d, n, m, f, g) in casos.items():
    rho, w_opt = omega_optimo(n, m, (b - a) / n, (d - c) / m)
    _, it_gs = poisson_sor(a, b, c, d, n, m, f, g, 1.0)
    _, it_sor = poisson_sor(a, b, c, d, n, m, f, g, w_opt)
    print(f"  {nombre}   {rho:.4f}  {w_opt:.4f}  {it_gs:6d}  {it_sor:8d}")

# Comprobación de que el omega de la fórmula es (casi) el mejor, en el caso c
a, b, c, d, n, m, f, g = casos["c"]
print("\nCaso c: iteraciones según omega")
for w_rel in (1.2, 1.4, 1.5, 1.56, 1.6, 1.7, 1.8):
    it = poisson_sor(a, b, c, d, n, m, f, g, w_rel)[1]
    print(f"  omega = {w_rel:.2f}: {it} iteraciones")
''')
ej("Burden 12.1 ej. 5 y 6 (SOR)",
r"""
Modifique el algoritmo de diferencias finitas para la ecuación de Poisson (Gauss-Seidel) de modo que use el método SOR,
\[
w_{ij}^{\text{nuevo}}=(1-\omega)\,w_{ij}^{\text{anterior}}+\omega\,z_{ij},
\]
donde $z_{ij}$ es el valor que daría Gauss-Seidel. Para el esquema de cinco puntos en un rectángulo con $n\times m$ subintervalos, el radio espectral de la matriz de Jacobi es $\rho_J=\dfrac{\cos(\pi/n)+\lambda\cos(\pi/m)}{1+\lambda}$, con $\lambda=h^2/k^2$, y el factor óptimo es
\[
\omega=\frac{2}{1+\sqrt{1-\rho_J^2}} .
\]
a) Aplique el método con el $\omega$ óptimo a los cuatro problemas del ejercicio anterior (a: $u=xy$; b: $u=\cos x\cos y$; c: $u=e^{xy}$; d: $u=xy\ln xy$), con tolerancia $10^{-6}$, y compare el número de iteraciones con el de Gauss-Seidel.

b) En el problema c), compruebe que el $\omega$ de la fórmula es prácticamente el mejor, probando otros valores.
""", BU + "ejercicios 5 y 6 del conjunto 12.1, p. 724 (fórmula del $\\omega$ óptimo: teorema 7.26, p. 465).",
codigo("U7-sor-optimo.py") + salida("U7-sor-optimo.py") + r"""
a) Con el $\omega$ óptimo el número de iteraciones baja a una fracción de las de Gauss-Seidel, y la ventaja crece con el tamaño de la malla (casos c y d, con 81 incógnitas). El teorema 7.26 de Burden se enuncia para matrices tridiagonales definidas positivas; la matriz de cinco puntos no es tridiagonal, pero tiene la misma propiedad que se usa en la demostración (es ``consistentemente ordenada''), y la fórmula sigue dando el valor óptimo, como confirma b).

b) El número de iteraciones es mínimo cerca del $\omega$ de la fórmula y aumenta si $\omega$ se aleja hacia 1 (Gauss-Seidel) o hacia 2.
""")

# 22. Chapra 29.19: Poisson en tres dimensiones
out22 = programa("U7-poisson-3d.py", r'''
# Ecuación de Poisson en un cubo unitario (Chapra, problema 29.19)
#   T_xx + T_yy + T_zz = f = -10,  T = 0 en las seis caras,  dx = dy = dz = 1/6
import numpy as np


def poisson_cubo(n, f):
    """Cubo unitario con n subintervalos por lado: (n-1)^3 incógnitas.
    Ecuación de siete puntos: suma de los 6 vecinos - 6 T = h^2 f."""
    h = 1 / n
    m = n - 1
    N = m**3
    idx = lambda i, j, k: (i - 1) + m * (j - 1) + m * m * (k - 1)
    A = np.zeros((N, N))
    b = np.full(N, h * h * f)
    for k in range(1, n):
        for j in range(1, n):
            for i in range(1, n):
                p = idx(i, j, k)
                A[p, p] = -6
                for (a, bb, c) in [(i + 1, j, k), (i - 1, j, k), (i, j + 1, k),
                                   (i, j - 1, k), (i, j, k + 1), (i, j, k - 1)]:
                    if 1 <= a <= m and 1 <= bb <= m and 1 <= c <= m:
                        A[p, idx(a, bb, c)] = 1   # en las caras T = 0
    T = np.linalg.solve(A, b).reshape(m, m, m)      # T[k-1, j-1, i-1]
    return T


T = poisson_cubo(6, -10)
print(f"h = 1/6: {T.size} incógnitas; T máxima (centro) = {T[2, 2, 2]:.5f}")
print("Plano z = 1/2:")
for j in range(4, -1, -1):
    print("  ".join(f"{T[2, j, i]:.5f}" for i in range(5)))
T12 = poisson_cubo(12, -10)
print(f"h = 1/12: T en el centro = {T12[5, 5, 5]:.5f}")
''')
import re
c22a = float(re.search(r"centro\) = ([0-9.]+)", out22).group(1))
c22b = float(re.search(r"h = 1/12: T en el centro = ([0-9.]+)", out22).group(1))
ej("Chapra 29.19",
r"""
La ecuación de Poisson en tres dimensiones es
\[
\frac{\partial^2T}{\partial x^2}+\frac{\partial^2T}{\partial y^2}+\frac{\partial^2T}{\partial z^2}=f(x,y,z).
\]
a) Deduzca la ecuación en diferencias de un nodo interior con $\Delta x=\Delta y=\Delta z=h$ (molécula de siete puntos).

b) Escriba un programa que calcule la distribución de temperatura dentro de un cubo unitario con $T=0$ en las seis caras y $f=-10$, con $h=1/6$. ¿Cuántas incógnitas hay? Dé la temperatura en el centro y en el plano $z=1/2$.

c) Repita con $h=1/12$ y comente.
""", CH + "problema 29.19, p. 677 (el inciso c se agregó).",
r"""
a) Con diferencias centradas en cada dirección:
\[
T_{i+1,j,k}+T_{i-1,j,k}+T_{i,j+1,k}+T_{i,j-1,k}+T_{i,j,k+1}+T_{i,j,k-1}-6T_{i,j,k}=h^2f .
\]
b)""" + codigo("U7-poisson-3d.py") + salida("U7-poisson-3d.py") + r"""
Con $h=1/6$ hay $5^3=125$ incógnitas. Como $f<0$ hay una fuente de calor uniforme y la temperatura es positiva, máxima en el centro y simétrica respecto a los tres planos medios. El programa arma la matriz completa; para mallas más finas conviene una matriz dispersa (\texttt{scipy.sparse}) o un método iterativo, porque con $h=1/12$ ya hay 1331 incógnitas.

c) Con $h=1/12$ la temperatura del centro pasa de """ + num(c22a, 5) + " a " + num(c22b, 5) + r""" (un cambio de """ + num((c22b - c22a) / c22b * 100, 1) + r"""~\%). Como el error es $O(h^2)$, al dividir $h$ entre 2 el error se divide aproximadamente entre 4; la extrapolación de Richardson, $(4T_{h/2}-T_h)/3=""" + num((4 * c22b - c22a) / 3, 4) + r"""$, estima el valor límite, de modo que con $h=1/6$ el error es de unas """ + num((4 * c22b - c22a) / 3 - c22a, 3) + r""" unidades.
""")

# ================================================================== APLICACIÓN
def poisson_cero(n, rhs):
    """Malla cuadrada con n x n nodos interiores, valor cero en el borde y
    T_{i+1,j}+T_{i-1,j}+T_{i,j+1}+T_{i,j-1}-4T_{i,j} = rhs[i,j] (rhs ya multiplicado por h^2)."""
    R = np.zeros((n + 2, n + 2)) + rhs
    reg = lambda T, i, j: (T[i + 1, j] + T[i - 1, j] + T[i, j + 1] + T[i, j - 1] - R[i, j]) / 4
    return Malla(n + 1, n + 1, interiores(n + 1, n + 1), reg, np.zeros((n + 2, n + 2))).directa()

# 23. Chapra 32.7 (deflexión de una placa)
E23, dz23, s23, q23, a23 = 2e11, 1e-2, 0.3, 33.6e3, 2.0
D23 = E23 * dz23 ** 3 / (12 * (1 - s23 ** 2))
def placa_deflexion(dx):
    n = round(a23 / dx) - 1
    u = poisson_cero(n, dx * dx * q23 / D23)
    z = poisson_cero(n, dx * dx * u)
    return n, u, z
n5, u5, z5 = placa_deflexion(0.5)
for (i, j), v in {(1, 1): -0.315, (2, 1): -0.401, (2, 2): -0.515}.items():
    cerca(u5[i, j], v, 0.0015)
for (i, j), v in {(1, 1): 0.063, (2, 1): 0.086, (2, 2): 0.118}.items():
    cerca(z5[i, j], v, 0.0015)
n4, u4, z4 = placa_deflexion(0.4)
def navier(x, y, a=a23, N=199):
    s = 0.0
    for m in range(1, N + 1, 2):
        for n in range(1, N + 1, 2):
            s += np.sin(m * np.pi * x / a) * np.sin(n * np.pi * y / a) / (m * n * ((m / a) ** 2 + (n / a) ** 2) ** 2)
    return 16 * q23 / (np.pi ** 6 * D23) * s
zc_nav = navier(1.0, 1.0); z08_nav = navier(0.8, 0.8)
ej("Chapra 32.7",
r"""
Una placa cuadrada de 2 m de lado, simplemente apoyada en sus bordes, soporta una carga uniforme $q=33.6$ kN/m$^2$. Su deflexión $z$ cumple
\[
\frac{\partial^4z}{\partial x^4}+2\frac{\partial^4z}{\partial x^2\partial y^2}+\frac{\partial^4z}{\partial y^4}=\frac qD,\qquad D=\frac{E\,\Delta z^3}{12(1-\sigma^2)},
\]
con $E=2\times10^{11}$ Pa, espesor $\Delta z=10^{-2}$ m y razón de Poisson $\sigma=0.3$. Con $u=\nabla^2z$ el problema se reduce a dos ecuaciones de Poisson que se resuelven una tras otra: primero $\nabla^2u=q/D$ con $u=0$ en el borde, y luego $\nabla^2z=u$ con $z=0$ en el borde.

a) Calcule $D$ y resuelva con $\Delta x=\Delta y=0.5$ m (9 nodos interiores). Compare con los resultados del libro: $u_{22}=-0.515$ y $z_{22}=0.118$ m.

b) Repita con $\Delta x=\Delta y=0.4$ m.

c) Compare la deflexión máxima con la de la solución analítica en serie (serie de Navier), que en el centro vale $z=""" + num(zc_nav, 4) + r"""$ m.
""", CH + "problema 32.7, p. 720 (sección 32.2, pp. 714--715; la serie de Navier se agregó como referencia).",
r"""
a) $D=\dfrac{(2\times10^{11})(10^{-2})^3}{12(1-0.09)}=""" + num(D23, 1) + r"""$ N$\cdot$m (el libro: $1.832\times10^4$). Con $\Delta x=0.5$, la primera ecuación en cada nodo es $u_{i+1,j}+u_{i-1,j}+u_{i,j+1}+u_{i,j-1}-4u_{ij}=\Delta x^2\,q/D=""" + num(0.25 * q23 / D23, 4) + r"""$, y la segunda, $z_{i+1,j}+z_{i-1,j}+z_{i,j+1}+z_{i,j-1}-4z_{ij}=\Delta x^2u_{ij}$:
\[
u:\ """ + tabla_malla(u5, [1, 2, 3], [1, 2, 3], d=4)[2:-2] + r"""\qquad
z\ (\text{m}):\ """ + tabla_malla(z5, [1, 2, 3], [1, 2, 3], d=4)[2:-2] + r"""
\]
Coinciden con el libro ($u_{11}=-0.315$, $u_{21}=-0.401$, $u_{22}=-0.515$; $z_{11}=0.063$, $z_{21}=0.086$, $z_{22}=0.118$).

b) Con $\Delta x=0.4$ hay $4\times4$ nodos interiores en $x,y=0.4,\,0.8,\,1.2,\,1.6$ m; el lado derecho de la primera ecuación es $0.16\,q/D=""" + num(0.16 * q23 / D23, 4) + r"""$:
""" + tabla_malla(z4, [1, 2, 3, 4], [1, 2, 3, 4], d=4) + r"""
La malla no tiene nodo en el centro; la deflexión mayor está en los cuatro nodos centrales, $z(0.8,0.8)=""" + num(z4[2, 2], 4) + r"""$ m.

c) La serie de Navier da $z(1,1)=""" + num(zc_nav, 4) + r"$ m y $z(0.8,0.8)=" + num(z08_nav, 4) + r"""$ m. Con $\Delta x=0.5$ el error en el centro es de """ + num(abs(z5[2, 2] - zc_nav) / zc_nav * 100, 1) + r"""~\%, y con $\Delta x=0.4$ el error en $(0.8,0.8)$ es de """ + num(abs(z4[2, 2] - z08_nav) / z08_nav * 100, 1) + r"""~\%: la malla fina es más exacta, como se espera de un método $O(\Delta x^2)$. (Las condiciones $z=0$ y $\nabla^2z=0$ en el borde corresponden a un apoyo simple, como indica la figura 32.4 del libro; el texto de la sección dice que también la pendiente es cero, lo que correspondería a un borde empotrado y no es lo que impone el método.)
""")

# 24. Chapra 32.6: membrana
n24 = 9; c24 = 0.6
Z24 = poisson_cero(n24, -c24 * 0.01)
def serie_membrana(x, y, N=401):
    s = 0.0
    for m in range(1, N + 1, 2):
        for n in range(1, N + 1, 2):
            s += np.sin(m * np.pi * x) * np.sin(n * np.pi * y) / (m * n * (m * m + n * n))
    return 16 * c24 / np.pi ** 4 * s
zc24 = serie_membrana(.5, .5)
ej("Chapra 32.6",
r"""
El desplazamiento $z$ de una membrana cuadrada de 1 cm de lado, con tensión uniforme $T$ y presión uniforme $P$, cumple la ecuación de Poisson
\[
\frac{\partial^2z}{\partial x^2}+\frac{\partial^2z}{\partial y^2}=-\frac PT,
\]
con $P/T=0.6$ cm$^{-1}$ y $z=0$ en los cuatro bordes. Use $\Delta x=\Delta y=0.1$ cm.

a) Escriba la ecuación en diferencias de un nodo interior. ¿Cuántas incógnitas hay?

b) Resuelva con Python, dé el desplazamiento máximo y los valores de la fila $y=0.5$ cm, y describa cómo sería la gráfica de contorno.

c) Compare el desplazamiento del centro con la solución en serie, que da $z(0.5,0.5)=""" + num(zc24, 5) + r"""$ cm.
""", CH + "problema 32.6, p. 720 (el inciso c se agregó).",
r"""
a) $z_{i+1,j}+z_{i-1,j}+z_{i,j+1}+z_{i,j-1}-4z_{ij}=-\Delta x^2\,\dfrac PT=-(0.01)(0.6)=-0.006$. Hay $9\times9=81$ incógnitas.

b) El desplazamiento máximo está en el centro: $z(0.5,0.5)=""" + num(Z24[5, 5], 5) + r"""$ cm. Fila $y=0.5$ cm ($x=0.1,\dots,0.9$):
\[
""" + ",\\ ".join(num(Z24[i, 5], 5) for i in range(1, 10)) + r"""
\]
Las curvas de nivel son cerradas alrededor del centro: casi circulares cerca de él y cada vez más parecidas al cuadrado cerca del borde, donde $z=0$. La solución es simétrica respecto a las dos medianas y a las dos diagonales (en Python, \texttt{plt.contour(X, Y, Z)}).

c) La diferencia con la solución en serie es de """ + num(abs(Z24[5, 5] - zc24) / zc24 * 100, 2) + r"""~\%: con 81 nodos el esquema de cinco puntos ya es muy exacto.
""")

# 25. Burden 12.1 ej. 8: placa de plata con generación de calor
n25, m25 = 15, 15
h25, k25 = 6 / n25, 5 / m25
x25 = h25 * np.arange(n25 + 1); y25 = k25 * np.arange(m25 + 1)
T25 = np.zeros((n25 + 1, m25 + 1))
T25[:, 0] = x25 * (6 - x25); T25[0, :] = y25 * (5 - y25)
lam25 = (h25 / k25) ** 2; f25 = -1.5 / 1.04
reg25 = lambda T, i, j: (T[i + 1, j] + T[i - 1, j] + lam25 * (T[i, j + 1] + T[i, j - 1]) - h25 ** 2 * f25) / (2 * (lam25 + 1))
S25 = Malla(n25, m25, interiores(n25, m25), reg25, T25).directa()
imax25 = np.unravel_index(np.argmax(S25[1:-1, 1:-1]), (n25 - 1, m25 - 1)); imax25 = (imax25[0] + 1, imax25[1] + 1)
L25 = Malla(n25, m25, interiores(n25, m25), lambda T, i, j: (T[i + 1, j] + T[i - 1, j] + lam25 * (T[i, j + 1] + T[i, j - 1])) / (2 * (lam25 + 1)), T25).directa()
dif25 = (S25 - L25)[1:-1, 1:-1].max(); p25 = np.unravel_index(np.argmax(S25 - L25), S25.shape)
pts25 = [(5, 3), (5, 6), (10, 6), (5, 12), (10, 12), (8, 8)]
ej("Burden 12.1 ej. 8",
r"""
Una placa rectangular de plata de $6\times5$ cm genera calor uniformemente a razón de $q=1.5$ cal/(cm$^3\cdot$s). Sea $x$ la distancia a lo largo del lado de 6 cm y $y$ a lo largo del de 5 cm, con el origen en una esquina. Los bordes se mantienen a
\[
u(x,0)=x(6-x),\quad u(x,5)=0,\quad 0\le x\le6;\qquad u(0,y)=y(5-y),\quad u(6,y)=0,\quad 0\le y\le5 .
\]
La temperatura de estado estacionario cumple la ecuación de Poisson
\[
\frac{\partial^2u}{\partial x^2}+\frac{\partial^2u}{\partial y^2}=-\frac qK,
\]
con conductividad $K=1.04$ cal/(cm$\cdot$°C$\cdot$s). Aproxime $u(x,y)$ con $h=0.4$ y $k=1/3$.

a) ¿Cuántas incógnitas hay? Escriba la ecuación de un nodo interior con $h\ne k$.

b) Resuelva con Python y dé la temperatura en algunos puntos y la máxima.
""", BU + "ejercicio 8 del conjunto 12.1, pp. 724--725.",
r"""
a) $n=6/0.4=15$ y $m=5/(1/3)=15$ subintervalos: $14\times14=196$ incógnitas. Con $(h/k)^2=1.44$:
\[
2(1.44+1)\,w_{ij}-(w_{i+1,j}+w_{i-1,j})-1.44\,(w_{i,j+1}+w_{i,j-1})=-h^2\left(-\frac qK\right),
\]
donde $-h^2(-q/K)=0.16\cdot1.5/1.04=""" + num(0.16 * 1.5 / 1.04, 6) + r"""$.
b)""" + tabla([("(x,y)", [f"({num(x25[i],1)},\\,{num(y25[j],2)})" for i, j in pts25]), ("u", [S25[p] for p in pts25])], d=4) + r"""
La temperatura máxima entre los nodos interiores es """ + num(S25[imax25], 3) + r"""~°C, en $(x,y)=(""" + num(x25[imax25[0]], 1) + ",\\," + num(y25[imax25[1]], 2) + r""")$, cerca de la esquina donde se unen los dos bordes calientes (en el borde, $u(x,0)$ llega a 9~°C y $u(0,y)$ a 6.25~°C). Para ver el efecto de la generación de calor, la misma placa sin fuente (ecuación de Laplace) da temperaturas menores en todo el interior; la diferencia máxima es de """ + num(dif25, 3) + r"""~°C, en $(x,y)=(""" + num(x25[p25[0]], 1) + ",\\," + num(y25[p25[1]], 2) + r""")$, cerca del centro de la placa, lejos de los bordes que fijan la temperatura.
""")
assert dif25 > 0 and (S25 >= L25 - 1e-12).all()

# 26. Chapra 32.12: cargas puntuales
n26 = 9
R26 = np.zeros((11, 11)); R26[7, 7] = -1 * 0.01; R26[3, 3] = 1 * 0.01   # Δ² ∇²V = -Δ² ρ/ε
V26 = poisson_cero(n26, R26)
ej("Chapra 32.12",
r"""
Use la ecuación de Poisson
\[
\frac{\partial^2V}{\partial x^2}+\frac{\partial^2V}{\partial y^2}=-\frac{\rho_v}{\varepsilon}
\]
para calcular el potencial eléctrico sobre una placa cuadrada unitaria ($1\times1$) con voltaje cero en los bordes y dos fuentes puntuales de carga: $\rho_v/\varepsilon=1$ en $(0.7,\,0.7)$ y $\rho_v/\varepsilon=-1$ en $(0.3,\,0.3)$. Use $\Delta x=\Delta y=0.1$ y modele cada carga como el valor de $\rho_v/\varepsilon$ en el nodo correspondiente (cero en los demás nodos).

a) Escriba la ecuación de un nodo interior general y la de los dos nodos con carga.

b) Resuelva y describa la distribución del potencial (máximo, mínimo y simetría).
""", CH + "problema 32.12, p. 721 (se fijó cómo representar las cargas puntuales en la malla).",
r"""
a) $V_{i+1,j}+V_{i-1,j}+V_{i,j+1}+V_{i,j-1}-4V_{ij}=-\Delta x^2\,(\rho_v/\varepsilon)_{ij}$. En los nodos sin carga el lado derecho es cero; en $(0.7,0.7)$ es $-0.01$ y en $(0.3,0.3)$ es $+0.01$. Hay 81 incógnitas.

b) Potencial en la diagonal $x=y$ ($0.1$ a $0.9$):
\[
""" + ",\\ ".join(num(V26[i, i], 5) for i in range(1, 10)) + r"""
\]
El máximo, $V=""" + num(V26.max(), 5) + r"""$, está en la carga positiva $(0.7,0.7)$ y el mínimo, $""" + num(V26.min(), 5) + r"""$, en la negativa $(0.3,0.3)$. La solución es antisimétrica respecto al centro: $V(x,y)=-V(1-x,1-y)$, de modo que $V=0$ en la otra diagonal ($x+y=1$), igual que en el borde. Lejos de las cargas el potencial es muy pequeño: el borde a cero ``absorbe'' su efecto. Las curvas de nivel son casi círculos alrededor de cada carga.
""")
assert np.allclose(V26, -V26[::-1, ::-1])

# 27. Chapra 32.4: reactor bidimensional
D27, k27, d27 = 0.5, 0.1, 2.5
nx27, ny27 = 12, 4
C0 = np.zeros((nx27 + 1, ny27 + 1))
C0[0, :] = 40
for i in range(nx27 + 1):
    if i * d27 >= 20 - 1e-9:
        C0[i, 0] = 100
fijo27 = lambda i, j: i == 0 or (j == 0 and i * d27 >= 20 - 1e-9)
nodos27 = [(i, j) for j in range(0, ny27 + 1) for i in range(0, nx27 + 1) if not fijo27(i, j)]
def v27(T, i, j):   # paredes: nodo imaginario reflejado
    if i > nx27: i = 2 * nx27 - i
    if j > ny27: j = 2 * ny27 - j
    if j < 0: j = -j
    return T[i, j]
den27 = 4 + k27 * d27 ** 2 / D27
reg27 = lambda T, i, j: (v27(T, i + 1, j) + v27(T, i - 1, j) + v27(T, i, j + 1) + v27(T, i, j - 1)) / den27
S27 = Malla(nx27, ny27, nodos27, reg27, C0).directa()
ej("Chapra 32.4",
r"""
Calcule la distribución de concentración en estado estacionario en un reactor rectangular de 30 m de largo ($x$) y 10 m de ancho ($y$). La EDP es
\[
D\left(\frac{\partial^2c}{\partial x^2}+\frac{\partial^2c}{\partial y^2}\right)-kc=0,
\]
con $D=0.5$ y $k=0.1$. En el borde izquierdo ($x=0$) hay una frontera abierta con $c=40$; en el tramo del borde inferior entre $x=20$ y $x=30$ entra el fluido con $c=100$; el resto del contorno son paredes, donde $\partial c/\partial n=0$. Use $\Delta x=\Delta y=2.5$ m.

a) Escriba la ecuación de un nodo interior y la de un nodo de pared.

b) Resuelva el sistema y describa cómo varía la concentración en el reactor.
""", CH + "problema 32.4, p. 720 (figura P32.4; se fijó la malla).",
r"""
a) Nodo interior: $D\,\dfrac{c_{i+1,j}+c_{i-1,j}+c_{i,j+1}+c_{i,j-1}-4c_{ij}}{\Delta x^2}-kc_{ij}=0$, es decir
\[
c_{ij}=\frac{c_{i+1,j}+c_{i-1,j}+c_{i,j+1}+c_{i,j-1}}{4+k\Delta x^2/D}=\frac{c_{i+1,j}+c_{i-1,j}+c_{i,j+1}+c_{i,j-1}}{""" + num(den27, 2) + r"""}.
\]
En una pared el nodo imaginario es el reflejo del vecino interior (derivada normal cero). Por ejemplo, en la pared superior ($j=4$): $c_{i,5}=c_{i,3}$, y la ecuación es $(c_{i+1,4}+c_{i-1,4}+2c_{i,3})/""" + num(den27, 2) + r"""$; en la esquina superior derecha se reflejan los dos vecinos. Hay """ + str(len(nodos27)) + r""" incógnitas (todos los nodos excepto los de $x=0$ y los del tramo de entrada).

b) Concentraciones (fila superior arriba; se muestran las columnas pares, $i=0,2,\dots,12$, es decir $x=0,5,\dots,30$ m):
""" + tabla_malla(S27, list(range(0, 13, 2)), [4, 3, 2, 1, 0][::-1], d=1) + r"""
La concentración es máxima junto a la entrada ($c=100$) y disminuye rápidamente al alejarse de ella, porque la sustancia se difunde y a la vez reacciona ($-kc$). Lo mismo ocurre desde la frontera abierta ($c=40$). La reacción es rápida frente a la difusión: la longitud característica $\sqrt{D/k}=\sqrt5\approx2.2$ m es mucho menor que el reactor, así que entre $x=10$ y $x=12.5$ m la concentración cae a """ + num(S27[4:6, :].min(), 1) + r"""--""" + num(S27[4:6, :].max(), 1) + r""": cada fuente solo influye en unos pocos metros. Con $\Delta x=2.5$ m la malla es gruesa para variaciones tan rápidas; conviene repetir con una malla más fina.
""")
assert S27[4:6, :].max() < 5

# ------------------------------------------------------------------ SALIDA
if __name__ == "__main__":
    escribir(EJ, BANCO, "el", "EDP elípticas: Laplace, Liebmann, flujo de calor y fronteras",
             {"basico": [1, 2, 3, 4, 5, 6], "intermedio": [7, 8, 9, 10, 11, 12],
              "avanzado": [13, 14, 15, 16, 17], "codigo": [18, 19, 20, 21, 22],
              "aplicacion": [23, 24, 25, 26, 27]}, "gen_elipticas.py")
    print(len(EJ), "ejercicios")
