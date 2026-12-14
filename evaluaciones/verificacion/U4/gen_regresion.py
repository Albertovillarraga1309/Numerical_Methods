"""Genera bancos/U4-regresion (ejercicios.tex y niveles.tex) y ejecuta los programas de codigo/.
Ejecutar: python3 verificacion/U4/gen_regresion.py
Todas las cifras de las soluciones se calculan aquí con NumPy y SciPy."""
import numpy as np
from scipy import stats
from lib4 import *

BANCO = "U4-regresion"
CARPETA = f"{RAIZ}/bancos/{BANCO}/codigo"
EJ = []
def ej(com, enun, fuente, sol):
    EJ.append((com, enun.strip(), fuente, sol.strip()))
def codigo(f):
    return r"\VerbatimInput[fontsize=\small,frame=single]{\RaizBanco bancos/" + BANCO + "/codigo/" + f + "}"
def salida(f):
    return r"\VerbatimInput[fontsize=\small,frame=lines,label=Salida]{\RaizBanco bancos/" + BANCO + "/codigo/" + f.replace(".py", "-salida.txt") + "}"
def signo(v, d=4):
    return ("+" if v >= 0 else "-") + num(abs(v), d)

# ================================================================== 1. Chapra 17.1
d = np.array([8.8, 9.5, 9.8, 9.4, 10.0, 9.4, 10.1, 9.2, 11.3, 9.4, 10.0, 10.4, 7.9, 10.4, 9.8,
              9.8, 9.5, 8.9, 8.8, 10.6, 10.1, 9.5, 9.6, 10.2, 8.9])
n = len(d); m = d.mean(); St = ((d - m) ** 2).sum(); s = d.std(ddof=1); t975 = stats.t.ppf(0.975, n - 1)
L, U = m - t975 * s / np.sqrt(n), m + t975 * s / np.sqrt(n)
hist = np.histogram(d, bins=np.arange(7.5, 11.51, 0.5))[0]
ej("Chapra 17.1",
r"""
Dados los siguientes datos:
\[
\begin{array}{ccccc}
8.8 & 9.5 & 9.8 & 9.4 & 10.0\\ 9.4 & 10.1 & 9.2 & 11.3 & 9.4\\ 10.0 & 10.4 & 7.9 & 10.4 & 9.8\\
9.8 & 9.5 & 8.9 & 8.8 & 10.6\\ 10.1 & 9.5 & 9.6 & 10.2 & 8.9
\end{array}
\]
determine a) la media, b) la desviación estándar, c) la varianza, d) el coeficiente de variación y e) el intervalo de confianza del 95~\% para la media. f) Construya un histograma usando un rango de $7.5$ a $11.5$ con intervalos de $0.5$.
""", CH + "problema 17.1, p. 381.",
rf"""
$n={n}$, $\sum y_i={num(d.sum())}$.

a) $\bar y=\dfrac{{{num(d.sum())}}}{{{n}}}={num(m)}$.

b) $S_t=\sum(y_i-\bar y)^2={num(St)}$; \ $s_y=\sqrt{{\dfrac{{S_t}}{{n-1}}}}=\sqrt{{\dfrac{{{num(St)}}}{{{n-1}}}}}={num(s)}$.

c) $s_y^2={num(s**2)}$.

d) $\text{{c.v.}}=\dfrac{{s_y}}{{\bar y}}\times100={num(s/m*100,2)}$~\%.

e) Con $n-1={n-1}$ grados de libertad, $t_{{0.025,{n-1}}}={num(t975,3)}$ (tabla $t$ de Student):
\[
\bar y\pm t\,\frac{{s_y}}{{\sqrt n}}={num(m)}\pm{num(t975,3)}\,\frac{{{num(s)}}}{{5}}
\ \Rightarrow\ \boxed{{{num(L)}\le\mu\le{num(U)}}}.
\]

f) Frecuencias en $[7.5,8)$, $[8,8.5)$, \dots, $[11,11.5]$: ${", ".join(map(str, hist))}$ (suman {hist.sum()}). El histograma es aproximadamente simétrico alrededor de $9.6$.
""")

# ================================================================== 2. Chapra 17.3
x2 = [0, 2, 4, 6, 9, 11, 12, 15, 17, 19]; y2 = [5, 6, 7, 6, 9, 8, 7, 10, 12, 12]
t_a, R = lineal(x2, y2)
t_b, Rb = lineal(y2, x2, nx="y", ny="x", tabla_completa=False)
ej("Chapra 17.3",
r"""
Utilice la regresión por mínimos cuadrados para ajustar una línea recta a
""" + datos(x2, y2) + r"""
Además de la pendiente y la intersección, calcule el error estándar de la estimación y el coeficiente de correlación. Después repita el problema, pero ahora haga la regresión de $x$ en función de $y$ (intercambie las variables). Interprete los resultados.
""", CH + "problema 17.3, p. 381.",
r"\textbf{Regresión de $y$ sobre $x$.}" + "\n" + t_a + "\n\n" + r"\textbf{Regresión de $x$ sobre $y$} (se intercambian las columnas):" + "\n" + t_b + rf"""

Interpretación: $r$ es el mismo (${num(R['r'],4)}$) porque mide la asociación lineal entre las dos variables, pero las rectas son distintas. Al despejar $x$ de la primera recta se obtendría $x=({num(-R['a0']/R['a1'])})+{num(1/R['a1'])}y$, que no coincide con la segunda: cada regresión minimiza los errores verticales de su propia variable dependiente. Las dos rectas solo coinciden si $r^2=1$.
""")

# ================================================================== 3. Chapra 17.4
x3 = [6, 7, 11, 15, 17, 21, 23, 29, 29, 37, 39]; y3 = [29, 21, 29, 14, 21, 15, 7, 7, 13, 0, 3]
t3, R = lineal(x3, y3)
yh = R['a0'] + R['a1'] * 10
ej("Chapra 17.4",
r"""
Use la regresión por mínimos cuadrados para ajustar una línea recta a
""" + datos(x3, y3) + r"""
Además de la pendiente y la intersección, calcule el error estándar de la estimación y el coeficiente de correlación. Haga una gráfica de los datos y la línea de regresión. Si otra persona hiciera una medición adicional $x=10$, $y=10$, ¿pensaría usted, con base en una evaluación visual y en el error estándar, que la medición es válida o inválida? Justifique.
""", CH + "problema 17.4, p. 381.",
t3 + rf"""

Punto adicional: la recta predice $\hat y(10)={num(R['a0'])}{signo(R['a1'])}(10)={num(yh)}$. El residuo sería $10-{num(yh)}={num(10-yh)}$, es decir, $|e|/s_{{y/x}}={num(abs(10-yh)/R['syx'],2)}$ errores estándar. Si los residuos se distribuyen normalmente, cerca del 95~\% de los datos quedan a menos de $2s_{{y/x}}$ de la recta; este punto queda a casi $3s_{{y/x}}$ y, en la gráfica, muy por debajo de los datos vecinos ($x=7$, $y=21$; $x=11$, $y=29$). La medición es \textbf{{sospechosa}} (probablemente inválida); conviene repetirla antes de descartarla.
""")

# ================================================================== 4. Chapra 17.5 (reescrito)
x4 = np.array([2, 4, 6, 7, 10, 11, 14, 17, 20.]); y4 = np.array([1, 2, 5, 2, 8, 7, 6, 9, 12.])
a1 = x4 @ y4 / (x4 @ x4); Sr4 = ((y4 - a1 * x4) ** 2).sum(); syx4 = np.sqrt(Sr4 / (len(x4) - 1))
t4, R4 = lineal(x4, y4)
ej("Chapra 17.5",
r"""
Se quiere ajustar el modelo de una recta que pasa por el origen,
\[
y=a_1x+e .
\]
a) Escriba la suma de los cuadrados de los residuos $S_r(a_1)$, derívela con respecto a $a_1$, iguale a cero y obtenga la fórmula de mínimos cuadrados para la pendiente.

b) Ajuste con ese modelo los datos siguientes y dibuje los datos con la recta obtenida:
""" + datos(x4, y4) + r"""
c) Calcule el error estándar de la estimación y compárelo con el de la recta $y=a_0+a_1x$.
""", CH + "problema 17.5, p. 381 (se reescribió el inciso a para no depender de las ecuaciones del libro).",
rf"""
a) $S_r=\sum_{{i=1}}^{{n}}(y_i-a_1x_i)^2$. Derivando:
\[
\frac{{dS_r}}{{da_1}}=-2\sum x_i(y_i-a_1x_i)=0
\ \Rightarrow\ a_1\sum x_i^2=\sum x_iy_i
\ \Rightarrow\ \boxed{{a_1=\frac{{\sum x_iy_i}}{{\sum x_i^2}}}}.
\]
Como $d^2S_r/da_1^2=2\sum x_i^2>0$, es un mínimo.

b) $\sum x_i^2={num(x4@x4)}$, $\sum x_iy_i={num(x4@y4)}$, de modo que $a_1=\dfrac{{{num(x4@y4)}}}{{{num(x4@x4)}}}={num(a1)}$ y $\boxed{{y={num(a1)}x}}$.

c) $S_r=\sum(y_i-{num(a1)}x_i)^2={num(Sr4)}$. El modelo tiene un solo parámetro, así que $s_{{y/x}}=\sqrt{{S_r/(n-1)}}=\sqrt{{{num(Sr4)}/8}}={num(syx4)}$.

Con intersección libre se obtiene $y={num(R4['a0'])}{signo(R4['a1'])}x$, con $S_r={num(R4['Sr'])}$ y $s_{{y/x}}={num(R4['syx'])}$. La intersección libre (${num(R4['a0'])}$) es pequeña frente a los valores de $y$, y los dos errores estándar son parecidos: el modelo por el origen es razonable si la física del problema exige $y(0)=0$.
""")

# ================================================================== 5. Chapra 17.6
x5 = [1, 2, 3, 4, 5, 6, 7, 8, 9]; y5 = [1, 1.5, 2, 3, 4, 5, 8, 10, 13]
t5a, R5 = lineal(x5, y5); t5b, P5 = polinomial(x5, y5, 2)
ej("Chapra 17.6",
r"""
Emplee la regresión por mínimos cuadrados para ajustar una línea recta a
""" + datos(x5, y5) + r"""
a) Además de la pendiente y la intersección, calcule el error estándar de la estimación y el coeficiente de correlación. Grafique los datos y la recta. Evalúe el ajuste.

b) Repita el cálculo del inciso a), pero use regresión polinomial para ajustar una parábola. Compare los resultados.
""", CH + "problema 17.6, p. 381.",
r"\textbf{a) Recta.}" + "\n" + t5a + r"""

Aunque $r^2$ es alto, los residuos tienen un patrón: son positivos en los extremos y negativos en el centro. Los datos son curvos y la recta no es adecuada.

\textbf{b) Parábola.}
""" + t5b + rf"""

Comparación: $s_{{y/x}}$ baja de ${num(R5['syx'])}$ a ${num(P5['syx'])}$ y $r^2$ sube de ${num(R5['r2'])}$ a ${num(P5['r2'])}$. La parábola describe la curvatura de los datos y es claramente mejor.
""")

# ================================================================== 6. Chapra 17.17
x6 = [3, 4, 5, 7, 8, 9, 11, 12]; y6 = [1.6, 3.6, 4.4, 3.4, 2.2, 2.8, 3.8, 4.6]
t6, P6 = polinomial(x6, y6, 3)
ej("Chapra 17.17",
r"""
Ajuste una ecuación cúbica a los datos siguientes:
""" + datos(x6, y6) + r"""
Además de los coeficientes, determine $r^2$ y $s_{y/x}$.
""", CH + "problema 17.17, p. 382.",
t6 + rf"""

El modelo cúbico explica el {num(100*P6['r2'],1)}~\% de la variación de $y$. Con 8 datos y 4 parámetros quedan solo 4 grados de libertad, por eso $s_{{y/x}}$ se divide entre $n-4$.
""")

# ================================================================== 7. Chapra 17.18
X7 = [[0, 1, 1, 2, 2, 3, 3, 4, 4], [0, 1, 2, 1, 2, 1, 2, 1, 2]]; y7 = [15.1, 17.9, 12.7, 25.6, 20.5, 35.1, 29.7, 45.4, 40.2]
t7, M7 = multiple(X7, y7)
ej("Chapra 17.18",
r"""
Utilice regresión lineal múltiple para ajustar
\[
\begin{array}{c|ccccccccc}
x_1 & 0 & 1 & 1 & 2 & 2 & 3 & 3 & 4 & 4\\ x_2 & 0 & 1 & 2 & 1 & 2 & 1 & 2 & 1 & 2\\ \hline
y & 15.1 & 17.9 & 12.7 & 25.6 & 20.5 & 35.1 & 29.7 & 45.4 & 40.2
\end{array}
\]
Calcule los coeficientes, el error estándar de la estimación y el coeficiente de correlación.
""", CH + "problema 17.18, p. 382.",
t7 + rf"""

Interpretación: $y$ aumenta unas {num(M7['a'][1],2)} unidades por cada unidad de $x_1$ y disminuye unas {num(-M7['a'][2],2)} por cada unidad de $x_2$. El ajuste es casi perfecto.
""")

# ================================================================== 8. Chapra 17.19
X8 = [[0, 0, 1, 2, 0, 1, 2, 2, 1], [0, 2, 2, 4, 4, 6, 6, 2, 1]]; y8 = [14, 21, 11, 12, 23, 23, 14, 6, 11]
t8, M8 = multiple(X8, y8)
ej("Chapra 17.19",
r"""
Use regresión lineal múltiple para ajustar
\[
\begin{array}{c|ccccccccc}
x_1 & 0 & 0 & 1 & 2 & 0 & 1 & 2 & 2 & 1\\ x_2 & 0 & 2 & 2 & 4 & 4 & 6 & 6 & 2 & 1\\ \hline
y & 14 & 21 & 11 & 12 & 23 & 23 & 14 & 6 & 11
\end{array}
\]
Calcule los coeficientes, el error estándar de la estimación y el coeficiente de correlación.
""", CH + "problema 17.19, p. 382.",
t8 + r"""

Los coeficientes resultan exactamente $a_0=44/3$, $a_1=-20/3$ y $a_2=7/3$, y $S_r=12$.
""")

# ================================================================== 9. Chapra 17.20
x9 = [0.2, 0.5, 0.8, 1.2, 1.7, 2, 2.3]; y9 = [500, 700, 1000, 1200, 2200, 2650, 3750]
t9, P9 = polinomial(x9, y9, 2)
ej("Chapra 17.20",
r"""
Ajuste una parábola a los datos siguientes:
""" + datos(x9, y9) + r"""
Calcule los coeficientes, $r^2$ y $s_{y/x}$. ¿Por qué este problema se resuelve con mínimos cuadrados \emph{lineales} aunque la curva no sea una recta?
""", CH + "problema 17.20, p. 382 (en el libro: «emplee regresión no lineal»).",
t9 + r"""

El modelo $y=a_0+a_1x+a_2x^2$ es no lineal en $x$ pero \textbf{lineal en los parámetros} $a_0,a_1,a_2$; por eso las ecuaciones normales forman un sistema lineal y no hace falta iterar. Una regresión no lineal (por ejemplo, Gauss-Newton) llegaría al mismo resultado.
""")

# ================================================================== 10. Chapra 17.24
N = np.array([1, 10, 100, 1e3, 1e4, 1e5, 1e6]); Sg = np.array([1100, 1000, 925, 800, 625, 550, 420.])
lx, ly = np.log10(N), np.log10(Sg)
t10, R10 = lineal(lx, ly, nx="X", ny="Y")
A10 = 10 ** R10['a0']
ej("Chapra 17.24",
r"""
Se prueba un material para estudiar la falla por fatiga cíclica: se aplica un esfuerzo (MPa) y se mide el número de ciclos $N$ necesario para que falle.
\[
\begin{array}{c|ccccccc}
N & 1 & 10 & 100 & 1000 & 10\,000 & 100\,000 & 1\,000\,000\\ \hline
\text{Esfuerzo (MPa)} & 1100 & 1000 & 925 & 800 & 625 & 550 & 420
\end{array}
\]
En una gráfica log-log del esfuerzo versus los ciclos, la tendencia es lineal. Use regresión por mínimos cuadrados para determinar la ecuación de mejor ajuste.
""", CH + "problema 17.24, pp. 382--383.",
rf"""
Modelo de potencias $\sigma=aN^b$; con $X=\log_{{10}}N$ y $Y=\log_{{10}}\sigma$ queda $Y=\log_{{10}}a+bX$.

Datos transformados: $X=0,1,\dots,6$; $Y=({", ".join(num(v,4) for v in ly)})$.
""" + t10 + rf"""

Entonces $b={num(R10['a1'])}$ y $a=10^{{{num(R10['a0'])}}}={num(A10,1)}$:
\[
\boxed{{\sigma={num(A10,1)}\,N^{{{num(R10['a1'])}}}}}\quad(\text{{MPa}}).
\]
Por ejemplo, para $N=10^4$ ciclos predice $\sigma={num(A10*1e4**R10['a1'],1)}$ MPa (medido: 625 MPa).
""")

# ================================================================== 11. Chapra 17.25
T11 = np.array([26.67, 93.33, 148.89, 315.56]); mu = np.array([1.35, 0.085, 0.012, 0.00075])
t11a, R11a = lineal(np.log10(T11), np.log10(mu), nx="X", ny="Y")
t11b, R11b = lineal(T11, np.log(mu), nx="T", ny="Z", tabla_completa=False)
ej("Chapra 17.25",
r"""
Los datos siguientes muestran la relación entre la viscosidad $\mu$ del aceite SAE 70 y su temperatura. Después de obtener el logaritmo de los datos, use regresión lineal para encontrar la ecuación de la recta que mejor se ajuste y el valor de $r^2$.
\[
\begin{array}{c|cccc}
T\ (^\circ\mathrm{C}) & 26.67 & 93.33 & 148.89 & 315.56\\ \hline
\mu\ (\mathrm{N\cdot s/m^2}) & 1.35 & 0.085 & 0.012 & 0.00075
\end{array}
\]
""", CH + "problema 17.25, p. 383.",
rf"""
Tomando logaritmos de las dos variables ($X=\log_{{10}}T$, $Y=\log_{{10}}\mu$):
""" + t11a + rf"""

Recta: $\log_{{10}}\mu={num(R11a['a0'])}{signo(R11a['a1'])}\log_{{10}}T$, es decir, $\boxed{{\mu={sig(10**R11a['a0'],4)}\,T^{{{num(R11a['a1'])}}}}}$, con $r^2={num(R11a['r2'])}$.

Comparación: si solo se toma el logaritmo de $\mu$ (modelo exponencial, $Z=\ln\mu$):
""" + t11b + rf"""

que da $\mu={num(np.exp(R11b['a0']))}\,e^{{{num(R11b['a1'],5)}T}}$ con $r^2={num(R11b['r2'])}$. El modelo log-log ajusta mejor ($r^2$ mayor).
""")

# ================================================================== 12. Chapra 17.26
dd = np.array([0, 4, 8, 12, 16, 20.]); bb = np.array([67, 84, 98, 125, 149, 185.])
t12l, R12l = lineal(dd, bb, nx="t", ny="B", tabla_completa=False)
t12p, P12 = polinomial(dd, bb, 2, nx="t", ny="B")
t12e, R12e = lineal(dd, np.log(bb), nx="t", ny="Z", tabla_completa=False)
pl = R12l['a0'] + 40 * R12l['a1']; pp = np.polyval(P12['a'][::-1], 40); pe = np.exp(R12e['a0'] + 40 * R12e['a1'])
ej("Chapra 17.26",
r"""
Los datos siguientes representan el crecimiento bacteriano en un cultivo líquido durante cierto número de días.
\[
\begin{array}{c|cccccc}
\text{Día} & 0 & 4 & 8 & 12 & 16 & 20\\ \hline
\text{Cantidad}\ (\times10^6) & 67 & 84 & 98 & 125 & 149 & 185
\end{array}
\]
Encuentre la ecuación de mejor ajuste a la tendencia de los datos. Pruebe varias posibilidades: lineal, parabólica y exponencial. Use el software de su elección (por ejemplo, Python) y obtenga la mejor ecuación para pronosticar la cantidad de bacterias después de 40 días.
""", CH + "problema 17.26, p. 383.",
r"\textbf{Lineal.}" + "\n" + t12l + r"""

\textbf{Parabólico.}
""" + t12p + r"""

\textbf{Exponencial} $B=\alpha e^{\beta t}$, con $Z=\ln B$:
""" + t12e + rf"""

$\alpha=e^{{{num(R12e['a0'])}}}={num(np.exp(R12e['a0']))}$, $\beta={num(R12e['a1'],5)}$: \ $B={num(np.exp(R12e['a0']))}\,e^{{{num(R12e['a1'],5)}t}}$.

\[
\begin{{array}}{{lccc}}
\text{{Modelo}} & r^2 & B(40)\ (\times10^6)\\ \hline
\text{{Lineal}} & {num(R12l['r2'])} & {num(pl,1)}\\
\text{{Parabólico}} & {num(P12['r2'])} & {num(pp,1)}\\
\text{{Exponencial}} & {num(R12e['r2'])} & {num(pe,1)}
\end{{array}}
\]
(el $r^2$ exponencial se calculó sobre $\ln B$). La recta es claramente peor. La parábola y la exponencial ajustan casi igual dentro de los datos, pero a 40 días (el doble del rango medido) sus pronósticos difieren mucho. Se recomienda el modelo \textbf{{exponencial}}, porque el crecimiento bacteriano sin limitaciones es exponencial (tasa proporcional a la población): $B(40)\approx{num(pe,0)}\times10^6$. Toda extrapolación tan lejana es incierta.
""")

# ================================================================== 13. Chapra 17.27
t13 = np.array([4, 8, 12, 16, 20, 24.]); c13 = np.array([1600, 1320, 1000, 890, 650, 560.])
tt13, R13 = lineal(t13, np.log(c13), nx="t", ny="Z")
c0 = np.exp(R13['a0']); k13 = R13['a1']; t200 = np.log(200 / c0) / k13
ej("Chapra 17.27",
r"""
Después de una tormenta se vigila la concentración de la bacteria \textit{E. coli} en un área de natación:
\[
\begin{array}{c|cccccc}
t\ (\mathrm{h}) & 4 & 8 & 12 & 16 & 20 & 24\\ \hline
c\ (\mathrm{CFU/100\ mL}) & 1600 & 1320 & 1000 & 890 & 650 & 560
\end{array}
\]
El tiempo se mide en horas después de finalizar la tormenta; CFU es «unidad de formación de colonia». Estime a) la concentración al final de la tormenta ($t=0$) y b) el tiempo en el que la concentración alcanzará $200$ CFU/100 mL. El modelo debe ser consistente con que las concentraciones negativas son imposibles y con que la concentración siempre disminuye con el tiempo.
""", CH + "problema 17.27, p. 383.",
rf"""
Una recta llegaría a valores negativos; el modelo exponencial $c=c_0e^{{kt}}$ con $k<0$ siempre es positivo y decreciente. Se linealiza con $Z=\ln c$:
""" + tt13 + rf"""

a) $c_0=e^{{{num(R13['a0'])}}}=\boxed{{{num(c0,1)}\ \text{{CFU/100 mL}}}}$, con $k={num(k13,5)}\ \mathrm{{h^{{-1}}}}$.

b) $200={num(c0,1)}\,e^{{{num(k13,5)}t}}\Rightarrow t=\dfrac{{\ln(200/{num(c0,1)})}}{{{num(k13,5)}}}=\boxed{{{num(t200,1)}\ \text{{h}}}}$.
""")

# ================================================================== 14. Chapra 17.28
from scipy.optimize import curve_fit
v = np.array([10, 20, 30, 40, 50, 60, 70, 80.]); F = np.array([25, 70, 380, 550, 610, 1220, 830, 1450.])
t14a, R14 = lineal(v, F, nx="v", ny="F")
t14b, R14b = lineal(np.log10(v), np.log10(F), nx="X", ny="Y")
a14 = 10 ** R14b['a0']; b14 = R14b['a1']; Sr14b = ((F - a14 * v ** b14) ** 2).sum()
(p, q), _ = curve_fit(lambda x, a, b: a * x ** b, v, F, p0=[a14, b14]); Sr14c = ((F - p * v ** q) ** 2).sum()
ej("Chapra 17.28",
r"""
Un objeto se suspende en un túnel de viento y se mide la fuerza para varias velocidades del viento:
""" + datos(v, F, r"v\ (\mathrm{m/s})", r"F\ (\mathrm{N})") + r"""
Emplee regresión por mínimos cuadrados para ajustar estos datos con a) una línea recta, b) una ecuación de potencias basada en transformaciones logarítmicas y c) un modelo de potencias basado en regresión no lineal. Muestre los resultados gráficamente.
""", CH + "problema 17.28, p. 383.",
r"\textbf{a) Recta.}" + "\n" + t14a + rf"""

La recta predice fuerzas negativas para $v<{num(-R14['a0']/R14['a1'],1)}$ m/s, lo que no tiene sentido físico.

\textbf{{b) Potencias con logaritmos}} ($X=\log_{{10}}v$, $Y=\log_{{10}}F$):
""" + t14b + rf"""

$a=10^{{{num(R14b['a0'])}}}={num(a14)}$, $b={num(b14)}$: $\boxed{{F={num(a14)}\,v^{{{num(b14)}}}}}$. En las unidades originales, $S_r={num(Sr14b,0)}$.

\textbf{{c) Regresión no lineal}}: se minimiza directamente $S_r(a,b)=\sum(F_i-av_i^b)^2$ con un método iterativo (Gauss-Newton o \texttt{{scipy.optimize.curve\_fit}}), partiendo de los valores de b). Resultado: $\boxed{{F={num(p)}\,v^{{{num(q)}}}}}$, con $S_r={num(Sr14c,0)}$.

Los ajustes b) y c) son diferentes: b) minimiza los errores de $\log F$ (da el mismo peso relativo a fuerzas pequeñas y grandes), y c) minimiza los errores de $F$ (su $S_r$ es menor). En la gráfica, b) sigue mejor los datos de baja velocidad, y c) los de alta velocidad. Física­mente, la fuerza de arrastre crece aproximadamente con $v^2$, lo que favorece a b).
""")

# ================================================================== 15. Chapra 20.39  (BÁSICO)
V = np.array([2, 3, 4, 5, 7, 10.]); I = np.array([5.2, 7.8, 10.7, 13, 19.3, 27.5])
t15, R15 = lineal(V, I, nx="V", ny="i")
a15 = V @ I / (V @ V); Sr15 = ((I - a15 * V) ** 2).sum()
ej("Chapra 20.39",
r"""
Los datos siguientes se tomaron de un experimento para medir la corriente en un conductor para varios voltajes aplicados:
""" + datos(V, I, r"V\ (\mathrm{V})", r"i\ (\mathrm{A})") + r"""
a) Con una regresión lineal, determine la corriente para un voltaje de $3.5$ V. Grafique la recta y los datos, y evalúe el ajuste.

b) Repita la regresión forzando la intersección a cero ($i=a_1V$). ¿Qué resistencia equivalente se obtiene?
""", CH + "problema 20.39, p. 450.",
r"a) " + t15 + rf"""

$i(3.5)={num(R15['a0'])}{signo(R15['a1'])}(3.5)=\boxed{{{num(R15['a0']+3.5*R15['a1'],3)}\ \text{{A}}}}$. El ajuste es muy bueno ($r^2={num(R15['r2'])}$).

b) $a_1=\dfrac{{\sum V_ii_i}}{{\sum V_i^2}}=\dfrac{{{num(V@I)}}}{{{num(V@V)}}}={num(a15)}$ A/V, así que $i={num(a15)}V$ y $i(3.5)={num(3.5*a15,3)}$ A. La resistencia equivalente es $R=1/a_1={num(1/a15)}\ \Omega$ (ley de Ohm). $S_r={num(Sr15)}$, apenas mayor que el de a) (${num(R15['Sr'])}$), lo que confirma que la intersección es casi nula.
""")

# ================================================================== 16. Chapra 17.8  (BÁSICO)
x16 = np.array([2.5, 3.5, 5, 6, 7.5, 10, 12.5, 15, 17.5, 20]); y16 = np.array([13, 11, 8.5, 8.2, 7, 6.2, 5.2, 4.8, 4.6, 4.3])
t16, R16 = lineal(np.log10(x16), np.log10(y16), nx="X", ny="Y")
a16 = 10 ** R16['a0']
ej("Chapra 17.8",
r"""
Ajuste los datos siguientes con el modelo de potencias $y=ax^b$. Use la ecuación resultante para pronosticar $y$ en $x=9$.
""" + datos(x16, y16) + "\n", CH + "problema 17.8, p. 381.",
rf"""
Linealización: $\log_{{10}}y=\log_{{10}}a+b\log_{{10}}x$, es decir, $Y=a_0+a_1X$ con $X=\log_{{10}}x$, $Y=\log_{{10}}y$.
""" + t16 + rf"""

$b=a_1={num(R16['a1'])}$, $a=10^{{a_0}}=10^{{{num(R16['a0'])}}}={num(a16)}$:
\[
y={num(a16)}\,x^{{{num(R16['a1'])}}},\qquad y(9)={num(a16)}(9)^{{{num(R16['a1'])}}}=\boxed{{{num(a16*9**R16['a1'],3)}}}.
\]
""")

# ================================================================== 17. Chapra 20.33  (BÁSICO)
T17 = np.array([6, 12, 18, 24, 30.]); k17 = np.array([0.14, 0.20, 0.31, 0.46, 0.69])
t17, R17 = lineal(T17 - 20, np.log(k17), nx="u", ny="Z")
k20 = np.exp(R17['a0']); th = np.exp(R17['a1'])
ej("Chapra 20.33",
r"""
El modelo $k=k_{20}\,\theta^{T-20}$ se usa en ingeniería ambiental para describir el efecto de la temperatura $T$ ($^\circ$C) sobre la rapidez de una reacción bioquímica $k$ (por día). Use una transformación para linealizar la ecuación, estime $k_{20}$ y $\theta$ con regresión lineal y prediga la rapidez de reacción a $T=17\,^\circ$C.
""" + datos(T17, k17, r"T\ (^\circ\mathrm{C})", r"k\ (\mathrm{d^{-1}})") + "\n", CH + "problema 20.33, p. 450.",
rf"""
$\ln k=\ln k_{{20}}+(T-20)\ln\theta$. Con $u=T-20$ y $Z=\ln k$ queda la recta $Z=a_0+a_1u$, donde $a_0=\ln k_{{20}}$ y $a_1=\ln\theta$.
""" + t17 + rf"""

$k_{{20}}=e^{{{num(R17['a0'])}}}={num(k20)}\ \mathrm{{d^{{-1}}}}$, \ $\theta=e^{{{num(R17['a1'])}}}={num(th)}$.
\[
k(17)={num(k20)}\,({num(th)})^{{-3}}=\boxed{{{num(k20*th**-3,4)}\ \mathrm{{d^{{-1}}}}}}.
\]
""")

# ================================================================== 18. Chapra 17.12  (INTERMEDIO)
c18 = np.array([0.5, 0.8, 1.5, 2.5, 4]); k18 = np.array([1.1, 2.4, 5.3, 7.6, 8.9])
t18, R18 = lineal(1 / c18 ** 2, 1 / k18, nx="X", ny="Y")
kmax = 1 / R18['a0']; cs = R18['a1'] * kmax
ej("Chapra 17.12",
r"""
Un investigador reporta los datos de un experimento que determina la tasa de crecimiento de bacterias $k$ (por día) en función de la concentración de oxígeno $c$ (mg/L). Se sabe que los datos se modelan con
\[
k=\frac{k_{\max}c^2}{c_s+c^2},
\]
donde $c_s$ y $k_{\max}$ son parámetros. Use una transformación para hacer lineal esta ecuación, estime $c_s$ y $k_{\max}$ con regresión lineal y pronostique la tasa de crecimiento para $c=2$ mg/L.
""" + datos(c18, k18, "c", "k") + "\n", CH + "problema 17.12, p. 382.",
rf"""
Invirtiendo: $\dfrac1k=\dfrac{{c_s+c^2}}{{k_{{\max}}c^2}}=\dfrac{{1}}{{k_{{\max}}}}+\dfrac{{c_s}}{{k_{{\max}}}}\,\dfrac{{1}}{{c^2}}$. Con $X=1/c^2$ y $Y=1/k$ resulta la recta $Y=a_0+a_1X$, con $a_0=1/k_{{\max}}$ y $a_1=c_s/k_{{\max}}$.
""" + t18 + rf"""

$k_{{\max}}=1/a_0={num(kmax)}\ \mathrm{{d^{{-1}}}}$ y $c_s=a_1k_{{\max}}={num(cs)}\ \mathrm{{(mg/L)^2}}$.
\[
k(2)=\frac{{{num(kmax)}(2)^2}}{{{num(cs)}+2^2}}=\boxed{{{num(kmax*4/(cs+4),3)}\ \mathrm{{d^{{-1}}}}}}.
\]
""")

# ================================================================== 19. Chapra 20.13  (INTERMEDIO)
H = np.array([182, 180, 179, 187, 189, 194, 195, 193, 200.]); W = np.array([74, 88, 94, 78, 84, 98, 76, 86, 96.])
A19 = np.array([1.92, 2.11, 2.15, 2.02, 2.09, 2.31, 2.02, 2.16, 2.31])
t19, M19 = multiple([np.log10(H), np.log10(W)], np.log10(A19), nombres=("X_1", "X_2"), ny="Y")
a0_19 = 10 ** M19['a'][0]; pred19 = a0_19 * 187 ** M19['a'][1] * 78 ** M19['a'][2]
ej("Chapra 20.13",
r"""
El área superficial $A$ del cuerpo humano se relaciona con la estatura $H$ y el peso $W$. Con los datos siguientes, desarrolle una ecuación de la forma $A=a_0H^{a_1}W^{a_2}$ para pronosticar el área y úsela para estimar el área de una persona de 187 cm y 78 kg.
\[
\begin{array}{c|ccccccccc}
H\ (\mathrm{cm}) & 182 & 180 & 179 & 187 & 189 & 194 & 195 & 193 & 200\\
W\ (\mathrm{kg}) & 74 & 88 & 94 & 78 & 84 & 98 & 76 & 86 & 96\\ \hline
A\ (\mathrm{m^2}) & 1.92 & 2.11 & 2.15 & 2.02 & 2.09 & 2.31 & 2.02 & 2.16 & 2.31
\end{array}
\]
""", CH + "problema 20.13, p. 446 (se indicó la forma del modelo, como en la sección 20.4).",
rf"""
Tomando logaritmos: $\log A=\log a_0+a_1\log H+a_2\log W$, que es una regresión lineal múltiple en $X_1=\log_{{10}}H$, $X_2=\log_{{10}}W$, $Y=\log_{{10}}A$.

""" + t19 + rf"""

$a_0=10^{{{num(M19['a'][0])}}}={sig(a0_19,4)}$, así que $A={sig(a0_19,4)}\,H^{{{num(M19['a'][1])}}}W^{{{num(M19['a'][2])}}}$.

Para $H=187$ cm y $W=78$ kg: $\boxed{{A\approx{num(pred19,3)}\ \mathrm{{m^2}}}}$. (Con tan pocos datos y estaturas en un rango estrecho, los exponentes tienen mucha incertidumbre.)
""")

# ================================================================== 20. Chapra 17.30  (AVANZADO)
Z = np.column_stack([v, v ** 2]); c20 = np.linalg.solve(Z.T @ Z, Z.T @ F); Sr20 = ((F - Z @ c20) ** 2).sum()
ej("Chapra 17.30",
r"""
Obtenga el ajuste por mínimos cuadrados del modelo
\[
y=a_1x+a_2x^2+e,
\]
es decir, un polinomio de segundo grado que pasa por el origen: escriba $S_r(a_1,a_2)$, derive con respecto a cada parámetro e iguale a cero para obtener las ecuaciones normales. Pruebe el resultado ajustando los datos del túnel de viento:
""" + datos(v, F, r"v\ (\mathrm{m/s})", r"F\ (\mathrm{N})") + "\n", CH + "problema 17.30, p. 383 (datos del problema 17.28).",
rf"""
$S_r=\sum(y_i-a_1x_i-a_2x_i^2)^2$.
\[
\frac{{\partial S_r}}{{\partial a_1}}=-2\sum x_i(y_i-a_1x_i-a_2x_i^2)=0,\qquad
\frac{{\partial S_r}}{{\partial a_2}}=-2\sum x_i^2(y_i-a_1x_i-a_2x_i^2)=0,
\]
\[
\begin{{bmatrix}}\sum x_i^2 & \sum x_i^3\\ \sum x_i^3 & \sum x_i^4\end{{bmatrix}}
\begin{{bmatrix}}a_1\\a_2\end{{bmatrix}}=\begin{{bmatrix}}\sum x_iy_i\\ \sum x_i^2y_i\end{{bmatrix}}.
\]
Con los datos: $\sum v^2={num((v**2).sum())}$, $\sum v^3={num((v**3).sum())}$, $\sum v^4={num((v**4).sum())}$, $\sum vF={num(v@F)}$, $\sum v^2F={num((v**2)@F)}$.
\[
{bmat(Z.T@Z)}\begin{{bmatrix}}a_1\\a_2\end{{bmatrix}}={vec(Z.T@F)}
\ \Rightarrow\ a_1={num(c20[0])},\ a_2={num(c20[1],5)}.
\]
$\boxed{{F={num(c20[0])}v{signo(c20[1],5)}v^2}}$, con $S_r={num(Sr20,0)}$. Es menor que el de la recta del problema 17.28 ($S_r={num(R14['Sr'],0)}$) aunque ambos modelos tienen dos parámetros, y además $F(0)=0$, como exige la física.
""")

# ================================================================== 21. Chapra 17.16  (AVANZADO)
x21 = np.array([5, 10, 15, 20, 25, 30, 35, 40, 45, 50.]); y21 = np.array([17, 24, 31, 33, 37, 37, 40, 40, 42, 41.])
St21 = ((y21 - y21.mean()) ** 2).sum()
_, L21 = lineal(x21, y21)
_, Pw = lineal(np.log10(x21), np.log10(y21)); aP = 10 ** Pw['a0']; SrP = ((y21 - aP * x21 ** Pw['a1']) ** 2).sum()
_, Sa = lineal(1 / x21, 1 / y21); a3 = 1 / Sa['a0']; b3 = Sa['a1'] * a3; SrS = ((y21 - a3 * x21 / (b3 + x21)) ** 2).sum()
_, Q21 = polinomial(x21, y21, 2)
def fila(nombre, eq, Sr, m):
    return rf"\text{{{nombre}}} & {eq} & {num(Sr,2)} & {num(1-Sr/St21,4)} & {num(np.sqrt(Sr/(10-m)),3)}\\"
ej("Chapra 17.16",
r"""
Dados los datos
""" + datos(x21, y21) + r"""
use regresión por mínimos cuadrados para ajustar a) una línea recta, b) una ecuación de potencias, c) una ecuación de tasa de crecimiento de saturación $y=\alpha\dfrac{x}{\beta+x}$ y d) una parábola. Grafique los datos con todas las curvas. ¿Alguna de las curvas es superior a las demás? Justifique.
""", CH + "problema 17.16, p. 382.",
rf"""
Linealizaciones: b) $\log y=\log a+b\log x$; c) $\dfrac1y=\dfrac1\alpha+\dfrac\beta\alpha\,\dfrac1x$ (recta en $1/x$, $1/y$). Los parámetros se obtienen con regresión lineal de los datos transformados; para comparar, $S_r$ se calcula siempre con los $y$ originales ($S_t={num(St21,2)}$).
\[
\begin{{array}}{{llccc}}
\text{{Modelo}} & \text{{Ecuación}} & S_r & r^2 & s_{{y/x}}\\ \hline
{fila("a) Recta", f"y={num(L21['a0'])}{signo(L21['a1'])}x", L21['Sr'], 2)}
{fila("b) Potencias", f"y={num(aP)}x^{{{num(Pw['a1'])}}}", SrP, 2)}
{fila("c) Saturación", rf"y={num(a3)}\dfrac{{x}}{{{num(b3)}+x}}", SrS, 2)}
{fila("d) Parábola", "y=" + P21 if (P21 := Q21['pol']) else "", Q21['Sr'], 3)}
\end{{array}}
\]
La parábola tiene el menor $S_r$, pero tiene un parámetro más y, como toda parábola con $a_2<0$, termina por decrecer: para $x>{num(-Q21['a'][1]/(2*Q21['a'][2]),1)}$ predice valores menores, lo que no parece corresponder a datos que se estabilizan. El modelo de potencias crece sin límite. Para estos datos, que crecen y tienden a un valor constante (cerca de 41), la forma de saturación es la más razonable físicamente, aunque su ajuste linealizado da más peso a los primeros datos y por eso su $S_r$ no es el menor. Una regresión no lineal del modelo de saturación (problema 17.21) mejora su ajuste.
""")

# ================================================================== 22-26: CÓDIGO
import shutil
os.makedirs(CARPETA, exist_ok=True)
def programa(nombre, texto):
    with open(f"{CARPETA}/{nombre}", "w") as f:
        f.write(texto.lstrip())
    return ejecutar(CARPETA, nombre)

programa("U4-regresion-lineal.py", r'''
# Regresión lineal por mínimos cuadrados (Chapra, problema 17.23)
import numpy as np


def regresion_lineal(x, y):
    """Ajusta y = a0 + a1*x. Devuelve a0, a1, s_y/x y r^2."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n < 3:
        raise ValueError("Se necesitan al menos 3 puntos para estimar s_y/x")
    sx, sy = x.sum(), y.sum()
    sxx, sxy = (x * x).sum(), (x * y).sum()
    den = n * sxx - sx**2
    if den == 0:
        raise ValueError("Todos los x son iguales: la pendiente no está definida")
    a1 = (n * sxy - sx * sy) / den
    a0 = sy / n - a1 * sx / n
    st = ((y - y.mean())**2).sum()          # dispersión alrededor de la media
    sr = ((y - a0 - a1 * x)**2).sum()       # dispersión alrededor de la recta
    syx = np.sqrt(sr / (n - 2))             # error estándar de la estimación
    r2 = (st - sr) / st                     # coeficiente de determinación
    return a0, a1, syx, r2


x = [0, 2, 4, 6, 9, 11, 12, 15, 17, 19]     # datos del problema 17.3
y = [5, 6, 7, 6, 9, 8, 7, 10, 12, 12]
a0, a1, syx, r2 = regresion_lineal(x, y)
print(f"y = {a0:.4f} + {a1:.4f} x")
print(f"s_y/x = {syx:.4f}   r^2 = {r2:.4f}   r = {np.sqrt(r2):.4f}")
print("Comprobación con np.polyfit:", np.round(np.polyfit(x, y, 1)[::-1], 4))
''')
ej("Chapra 17.23",
r"""
Escriba en Python una función \texttt{regresion\_lineal(x, y)} que ajuste una recta por mínimos cuadrados con las fórmulas de las sumas (sin usar \texttt{polyfit}) y que devuelva $a_0$, $a_1$, el error estándar de la estimación $s_{y/x}$ y el coeficiente de determinación $r^2$. Incluya comentarios y controle los casos en que el cálculo no es posible. Pruébela con los datos
""" + datos(x2, y2) + r"""
y compare con \texttt{numpy.polyfit}.
""", CH + "problema 17.23, p. 382 (datos del problema 17.3).",
codigo("U4-regresion-lineal.py") + salida("U4-regresion-lineal.py") + r"""
Los controles evitan dos fallas: con $n<3$ no hay grados de libertad para $s_{y/x}$ ($n-2=0$), y si todos los $x$ son iguales el denominador de $a_1$ es cero. Para conjuntos de datos con valores muy grandes conviene centrar $x$ (restar $\bar x$) antes de calcular las sumas, para reducir los errores de redondeo.
""")

programa("U4-polinomial-grados.py", r'''
# Regresión polinomial de grado m con ecuaciones normales (Chapra, problema 20.37)
import numpy as np


def regresion_polinomial(x, y, m):
    """Coeficientes a0..am, s_y/x y r^2 del polinomio de grado m."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = len(x)
    if n <= m + 1:
        raise ValueError("Se necesitan más de m+1 puntos")
    # Matriz de las ecuaciones normales: A[i][j] = suma de x^(i+j)
    A = np.array([[np.sum(x**(i + j)) for j in range(m + 1)] for i in range(m + 1)])
    b = np.array([np.sum(x**i * y) for i in range(m + 1)])
    a = np.linalg.solve(A, b)
    yhat = sum(a[k] * x**k for k in range(m + 1))
    sr = np.sum((y - yhat)**2)
    st = np.sum((y - y.mean())**2)
    return a, np.sqrt(sr / (n - (m + 1))), 1 - sr / st


i = [0.25, 0.75, 1.25, 1.5, 2.0]
V = [-0.45, -0.6, 0.70, 1.88, 6.0]
for m in range(1, 4):
    a, syx, r2 = regresion_polinomial(i, V, m)
    p = sum(a[k] * 1.15**k for k in range(m + 1))
    print(f"grado {m}: a = {np.round(a, 4)}")
    print(f"         s_y/x = {syx:.4f}  r2 = {r2:.4f}  V(1.15) = {p:.4f}")
print("grado 4: con 5 puntos el polinomio interpola (n - (m+1) = 0: no hay s_y/x)")
''')
ej("Chapra 20.37",
r"""
Se mide la caída de voltaje $V$ a través de un resistor para varios valores de corriente $i$:
\[
\begin{array}{c|ccccc}
i & 0.25 & 0.75 & 1.25 & 1.5 & 2.0\\ \hline V & -0.45 & -0.6 & 0.70 & 1.88 & 6.0
\end{array}
\]
Escriba en Python una función que haga regresión polinomial de grado $m$ resolviendo las ecuaciones normales y que devuelva los coeficientes, $s_{y/x}$ y $r^2$. Úsela con grados 1 a 3 y estime $V(1.15)$ con cada uno. ¿Qué pasa con el grado 4? ¿Qué grado recomienda?
""", CH + "problema 20.37, p. 450 (datos del problema 20.36).",
codigo("U4-polinomial-grados.py") + salida("U4-polinomial-grados.py") + r"""
$s_{y/x}$ baja mucho del grado 1 al 2 y poco del 2 al 3; el grado 3 deja un solo grado de libertad ($n-4=1$), así que su $s_{y/x}$ es poco confiable. Con 5 puntos, el grado 4 pasa exactamente por los datos: ya no es regresión sino interpolación. Se recomienda el grado 2 o 3 (el 2 si se prefiere el modelo más sencillo con buen ajuste). Además, las ecuaciones normales se vuelven mal condicionadas al subir el grado; para grados altos es mejor \texttt{np.linalg.lstsq} o \texttt{np.polyfit}.
""")

programa("U4-oxigeno-multiple.py", r'''
# Regresión lineal múltiple: oxígeno disuelto en función de T y del cloruro
# (Chapra, problema 20.23)
import numpy as np

T = np.array([0, 5, 10, 15, 20, 25, 30], dtype=float)
o = {0: [14.6, 12.8, 11.3, 10.1, 9.09, 8.26, 7.56],      # c = 0 g/L
     10: [12.9, 11.3, 10.1, 9.03, 8.17, 7.46, 6.85],     # c = 10 g/L
     20: [11.4, 10.3, 8.96, 8.08, 7.35, 6.73, 6.20]}     # c = 20 g/L

# Se arma una fila por cada par (T, c): 21 datos
x1 = np.concatenate([T, T, T])
x2 = np.concatenate([np.full(7, c) for c in o])
y = np.concatenate([o[c] for c in o])

Z = np.column_stack([np.ones_like(x1), x1, x2])         # modelo y = a0 + a1 T + a2 c
a = np.linalg.solve(Z.T @ Z, Z.T @ y)                    # ecuaciones normales
sr = np.sum((y - Z @ a)**2)
st = np.sum((y - y.mean())**2)
print(f"o = {a[0]:.4f} + ({a[1]:.4f}) T + ({a[2]:.4f}) c")
print(f"s_y/x = {np.sqrt(sr / (len(y) - 3)):.4f}   r2 = {1 - sr / st:.4f}")
print(f"o(T=17, c=5) = {a[0] + a[1] * 17 + a[2] * 5:.3f} mg/L")
''')
ej("Chapra 20.23",
r"""
La tabla da la concentración de saturación de oxígeno disuelto $o$ (mg/L) en agua en función de la temperatura $T$ y de la concentración de cloruro $c$:
\[
\begin{array}{c|ccc}
T\ (^\circ\mathrm{C}) & c=0\ \mathrm{g/L} & c=10\ \mathrm{g/L} & c=20\ \mathrm{g/L}\\ \hline
0 & 14.6 & 12.9 & 11.4\\ 5 & 12.8 & 11.3 & 10.3\\ 10 & 11.3 & 10.1 & 8.96\\ 15 & 10.1 & 9.03 & 8.08\\
20 & 9.09 & 8.17 & 7.35\\ 25 & 8.26 & 7.46 & 6.73\\ 30 & 7.56 & 6.85 & 6.20
\end{array}
\]
Escriba un programa en Python que use regresión lineal múltiple para obtener una ecuación $o=a_0+a_1T+a_2c$, calcule $s_{y/x}$ y $r^2$, y estime el oxígeno disuelto para $c=5$ g/L y $T=17\,^\circ$C.
""", CH + "problema 20.23, p. 448 (tabla P20.21).",
codigo("U4-oxigeno-multiple.py") + salida("U4-oxigeno-multiple.py") + r"""
El modelo explica bien la tendencia, pero la relación con $T$ es curva (la caída es más rápida a baja temperatura), por lo que los residuos tienen un patrón. Por eso el libro propone en el problema 20.24 un polinomio cúbico en $T$ más un término lineal en $c$.
""")

programa("U4-gauss-newton.py", r'''
# Regresión no lineal con Gauss-Newton: y = a x exp(b x)
# (Chapra, problemas 17.11 y 17.31)
import numpy as np

x = np.array([0.1, 0.2, 0.4, 0.6, 0.9, 1.3, 1.5, 1.7, 1.8])
y = np.array([0.75, 1.25, 1.45, 1.25, 0.85, 0.55, 0.35, 0.28, 0.18])

# 1) Linealización (17.11): ln(y/x) = ln a + b x
b_lin, ln_a = np.polyfit(x, np.log(y / x), 1)
a_lin = np.exp(ln_a)
sr = np.sum((y - a_lin * x * np.exp(b_lin * x))**2)
print(f"Linealizado:  a = {a_lin:.4f}  b = {b_lin:.4f}  Sr = {sr:.5f}")


def gauss_newton(a, b, tol=1e-8, imax=50):
    for k in range(1, imax + 1):
        f = a * x * np.exp(b * x)
        # Jacobiano: derivadas parciales de f con respecto a a y b
        J = np.column_stack([x * np.exp(b * x), a * x**2 * np.exp(b * x)])
        delta = np.linalg.solve(J.T @ J, J.T @ (y - f))
        a, b = a + delta[0], b + delta[1]
        if np.max(np.abs(delta / np.array([a, b]))) < tol:
            return a, b, k
    raise RuntimeError("Gauss-Newton no convergió")


a, b, k = gauss_newton(a_lin, b_lin)    # se parte del resultado linealizado
sr = np.sum((y - a * x * np.exp(b * x))**2)
print(f"Gauss-Newton: a = {a:.4f}  b = {b:.4f}  Sr = {sr:.5f}  ({k} iteraciones)")
''')
ej("Chapra 17.31",
r"""
El modelo $y=a\,x\,e^{bx}$ se quiere ajustar a los datos
\[
\begin{array}{c|ccccccccc}
x & 0.1 & 0.2 & 0.4 & 0.6 & 0.9 & 1.3 & 1.5 & 1.7 & 1.8\\ \hline
y & 0.75 & 1.25 & 1.45 & 1.25 & 0.85 & 0.55 & 0.35 & 0.28 & 0.18
\end{array}
\]
a) Haga lineal el modelo y estime $a$ y $b$ con regresión lineal (problema 17.11).

b) Escriba en Python el método de Gauss-Newton para estimar $a$ y $b$ con regresión no lineal, partiendo de los valores de a). Compare la suma de los cuadrados de los residuos $S_r$ de los dos ajustes.
""", CH + "problemas 17.11 y 17.31, pp. 382--383.",
r"""
a) $\ln(y/x)=\ln a+bx$: es una recta en $x$ y $Y=\ln(y/x)$.

b) En cada iteración, Gauss-Newton lineariza el modelo con el jacobiano $[J]$ (derivadas con respecto a $a$ y $b$) y resuelve $[J]^T[J]\{\Delta\}=[J]^T\{y-f\}$.
""" + codigo("U4-gauss-newton.py") + salida("U4-gauss-newton.py") + r"""
El ajuste no lineal tiene menor $S_r$ porque minimiza los errores en $y$; la linealización minimiza los errores de $\ln(y/x)$. Gauss-Newton necesita un buen valor inicial: el resultado linealizado es una buena elección.
""")

programa("U4-distancia-frenado.py", r'''
# Distancia de detención de un automóvil (Chapra, problema 20.51)
import numpy as np

v = np.array([30, 45, 60, 75, 90, 120], dtype=float)            # km/h
pensamiento = np.array([5.6, 8.5, 11.1, 14.5, 16.7, 22.4])       # m
frenado = np.array([5.0, 12.3, 21.0, 32.9, 47.6, 84.7])          # m


def r2(y, yhat):
    return 1 - np.sum((y - yhat)**2) / np.sum((y - y.mean())**2)


# Pensamiento: recta por el origen (distancia = velocidad x tiempo de reacción)
k = (v @ pensamiento) / (v @ v)
print(f"pensamiento = {k:.5f} v      r2 = {r2(pensamiento, k*v):.4f}"
      f"   (tiempo de reacción = {k*3.6:.3f} s)")

# Frenado: potencia por linealización log-log
b, log_a = np.polyfit(np.log10(v), np.log10(frenado), 1)
a = 10**log_a
print(f"frenado = {a:.5f} v^{b:.4f}  r2 = {r2(frenado, a*v**b):.4f}")

total = k * 110 + a * 110**b
print(f"Distancia total a 110 km/h = {k*110:.1f} + {a*110**b:.1f} = {total:.1f} m")
''')
ej("Chapra 20.51",
r"""
La distancia necesaria para detener un automóvil tiene una componente de pensamiento (reacción) y una de frenado, y ambas dependen de la velocidad:
\[
\begin{array}{c|cccccc}
\text{Velocidad (km/h)} & 30 & 45 & 60 & 75 & 90 & 120\\ \hline
\text{Pensamiento (m)} & 5.6 & 8.5 & 11.1 & 14.5 & 16.7 & 22.4\\
\text{Frenado (m)} & 5.0 & 12.3 & 21.0 & 32.9 & 47.6 & 84.7
\end{array}
\]
Escriba un programa en Python que obtenga la ecuación de mejor ajuste para cada componente (justifique el modelo elegido) y estime la distancia total de detención de un auto que viaja a 110 km/h.
""", CH + "problema 20.51, p. 451.",
codigo("U4-distancia-frenado.py") + salida("U4-distancia-frenado.py") + r"""
Modelos: la distancia de pensamiento es velocidad por tiempo de reacción, así que se usa una recta por el origen (sale un tiempo de reacción cercano a 0.7 s). La distancia de frenado crece con la energía cinética, proporcional a $v^2$; el modelo de potencias da un exponente cercano a 2, lo que confirma la física. Pronosticar en 110 km/h es interpolar (está dentro del rango medido), por eso el resultado es confiable.
""")

# ================================================================== 27-28: APLICACIÓN
di = np.array([1, 2, 4, 6, 8, 10.]); VL = np.array([5.5, 12.5, 17.5, 32, 38, 49])
t27, R27 = lineal(di, VL, nx="u", ny="V")
L0 = di @ VL / (di @ di)
ej("Chapra 20.40",
r"""
La caída de voltaje en un inductor sigue la ley de Faraday, $V_L=L\,\dfrac{di}{dt}$, donde $L$ es la inductancia (H). Con los datos siguientes, estime $L$:
""" + datos(di, VL, r"di/dt\ (\mathrm{A/s})", r"V_L\ (\mathrm{V})") + r"""
¿Qué significado tiene, si lo hay, la intersección de la recta de regresión? ¿Qué modelo usaría?
""", CH + "problema 20.40, p. 450.",
r"Con $u=di/dt$:" + "\n" + t27 + rf"""

La pendiente estima $L\approx{num(R27['a1'])}$ H. La intersección (${num(R27['a0'])}$ V) no tiene significado físico: la ley de Faraday exige $V_L=0$ cuando $di/dt=0$; su valor solo refleja el error de las mediciones. Es preferible ajustar la recta por el origen: $L=\dfrac{{\sum u_iV_i}}{{\sum u_i^2}}=\dfrac{{{num(di@VL)}}}{{{num(di@di)}}}=\boxed{{{num(L0)}\ \text{{H}}}}$.
""")

t28 = np.array([0, 5, 10, 15, 20.]); p28 = np.array([100, 200, 450, 950, 2000.])
tt28, R28 = lineal(t28, np.log(p28), nx="t", ny="Z")
p0 = np.exp(R28['a0'])
ej("Chapra 20.45",
r"""
La población $p$ de una comunidad pequeña en los suburbios de una ciudad crece con rapidez durante 20 años:
""" + datos(t28, p28, r"t\ (\text{años})", "p") + r"""
Como ingeniero de una empresa de infraestructura, debe pronosticar la población dentro de 5 años ($t=25$) para anticipar la demanda de energía. Use un modelo exponencial y regresión lineal.
""", CH + "problema 20.45, p. 451.",
rf"""
Modelo $p=p_0e^{{kt}}$; con $Z=\ln p$: $Z=\ln p_0+kt$.
""" + tt28 + rf"""

$p_0=e^{{{num(R28['a0'])}}}={num(p0,1)}$ y $k={num(R28['a1'],5)}$ por año (la población se duplica cada $\ln2/k={num(np.log(2)/R28['a1'],2)}$ años).
\[
p(25)={num(p0,1)}\,e^{{{num(R28['a1'],5)}(25)}}\approx\boxed{{{num(p0*np.exp(25*R28['a1']),0)}\ \text{{habitantes}}}}.
\]
Es una extrapolación: supone que el crecimiento exponencial continúa, lo que no puede durar indefinidamente (los recursos y el espacio lo limitan).
""")

# ------------------------------------------------------------------ SALIDA
if __name__ == "__main__":
    escribir(EJ, BANCO, "linReg", "Regresión por mínimos cuadrados",
             {"basico": [1, 2, 3, 15, 16, 17], "intermedio": [5, 6, 7, 10, 18, 19],
              "avanzado": [4, 8, 9, 20, 21], "codigo": [22, 23, 24, 25, 26],
              "aplicacion": [11, 12, 13, 14, 27, 28]}, "gen_regresion.py")
    print(len(EJ), "ejercicios")
