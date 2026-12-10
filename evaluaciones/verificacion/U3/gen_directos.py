"""Genera bancos/U3-sistemas-directos (ejercicios.tex y niveles.tex).
Ejecutar desde cualquier carpeta: python3 verificacion/U3/gen_directos.py
Todas las cifras de las soluciones se calculan aquí con NumPy."""
import os
import numpy as np
from lib import *

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

EJ = []   # (nombre, comentario, enunciado, fuente, solucion)
def ej(com, enun, fuente, sol):
    EJ.append((com, enun.strip(), fuente, sol.strip()))

CH = "Chapra y Canale, 7.ª ed., "
BU = "Burden y Faires, \\emph{Numerical Analysis}, 9.ª ed., "

def sistema(A, b, var="x"):
    """LaTeX de un sistema en forma de ecuaciones alineadas."""
    filas = []
    for fila, bi in zip(A, b):
        t = ""
        for j, a in enumerate(fila):
            if abs(a) < 1e-15:
                t += " & "; continue
            s = "-" if a < 0 else ("+" if t.strip(" &") else "")
            c = "" if abs(abs(a) - 1) < 1e-15 else num(abs(a), 6)
            t += f" & {s}{c}{var}_{{{j+1}}}"
        filas.append(t.lstrip(" &") + " &= " + num(bi, 6))
    return "\\begin{alignat*}{1}" + "\\\\ ".join(f.replace(" & ", " ") for f in filas) + "\\end{alignat*}"

def sis(A, b, var="x"):
    rows = []
    for fila, bi in zip(A, b):
        t = ""
        for j, a in enumerate(fila):
            if abs(a) < 1e-15:
                continue
            sgn = "-" if a < 0 else ("+" if t else "")
            c = "" if abs(abs(a) - 1) < 1e-15 else num(abs(a), 6)
            t += f"{sgn}{c}{var}_{{{j+1}}}"
        rows.append(t + " &= " + num(bi, 6))
    return "\\begin{aligned}" + "\\\\ ".join(rows) + "\\end{aligned}"

def comprobar(A, x, b):
    r = np.array(A, float) @ np.array(x, float) - np.array(b, float)
    return f"Comprobación: $\\|Ax-b\\|_\\infty={sig(max(abs(r)) if max(abs(r))>1e-12 else 0,2)}$."

# ------------------------------------------------------------------ BÁSICO
# 1. Chapra 9.1
A = np.array([[0, 2, 6], [-1, 0, -1], [8, 5, 0]], float)  # orden x1 x2 x3
b = np.array([8, -2, 13], float)
AAT = A @ A.T
ej("Chapra 9.1",
r"""
Considere el sistema
\[
8 = 6x_3 + 2x_2,\qquad 2 - x_1 = x_3,\qquad 5x_2 + 8x_1 = 13.
\]
\begin{enumerate}[a)]
\item Escríbalo en forma matricial $[A]\{x\}=\{b\}$, con las incógnitas en el orden $x_1,x_2,x_3$.
\item Calcule el producto $[A][A]^T$. ¿Qué propiedad tiene la matriz resultante?
\end{enumerate}
""", CH + "problema 9.1, p. 216.",
r"""
a) Se pasan las incógnitas al lado izquierdo y se ordenan:
\[
2x_2+6x_3=8,\qquad -x_1-x_3=-2,\qquad 8x_1+5x_2=13
\ \Rightarrow\
""" + bmat(A) + r"""\begin{bmatrix}x_1\\ x_2\\ x_3\end{bmatrix}=""" + vec(b) + r""".
\]
(La segunda ecuación también puede escribirse $x_1+x_3=2$, multiplicando por $-1$.)

b)
\[
[A][A]^T=""" + bmat(A) + bmat(A.T) + "=" + bmat(AAT) + r""".
\]
El resultado es simétrico, como todo producto $[A][A]^T$: $\left([A][A]^T\right)^T=[A][A]^T$.
""")

# 2. Chapra 9.4
A = np.array([[4, -8], [-1, 6]], float); b = np.array([-24, 34], float)
x = np.linalg.solve(A, b)
ej("Chapra 9.4",
r"""
Resuelva gráficamente el sistema
\[
4x_1-8x_2=-24,\qquad -x_1+6x_2=34
\]
y compruebe el resultado por eliminación de incógnitas y sustituyendo en las ecuaciones.
""", CH + "problema 9.4, p. 217.",
r"""
Se despeja $x_2$ en cada ecuación para graficar dos rectas:
\[
x_2=\tfrac12x_1+3,\qquad x_2=\tfrac16x_1+\tfrac{34}{6}.
\]
Las rectas se cortan en $(x_1,x_2)=(""" + num(x[0]) + "," + num(x[1]) + r""")$.

Eliminación: al multiplicar la segunda ecuación por 4 y sumarla a la primera, $16x_2=112$, así que $x_2=7$ y $x_1=(-24+56)/4=8$.

Comprobación: $4(8)-8(7)=-24$ y $-8+6(7)=34$.
""")

# 3. Chapra 9.6
A = np.array([[0, 2, 5], [2, 1, 1], [3, 1, 0]], float); b = np.array([9, 9, 10], float)
D = np.linalg.det(A); x = np.linalg.solve(A, b)
def cramer(A, b):
    t = []
    for j in range(3):
        Aj = A.copy(); Aj[:, j] = b
        t.append((np.linalg.det(Aj)))
    return t
dj = cramer(A, b)
ej("Chapra 9.6",
r"""
Para el sistema
\[
2x_2+5x_3=9,\qquad 2x_1+x_2+x_3=9,\qquad 3x_1+x_2=10:
\]
\begin{enumerate}[a)]
\item calcule el determinante de la matriz de coeficientes;
\item use la regla de Cramer para hallar $x_1$, $x_2$ y $x_3$;
\item sustituya el resultado en las ecuaciones originales para comprobarlo.
\end{enumerate}
""", CH + "problema 9.6, p. 217.",
r"""
a) $A=""" + bmat(A) + r"""$. Por cofactores de la primera fila:
\[
D=0\begin{vmatrix}1&1\\1&0\end{vmatrix}-2\begin{vmatrix}2&1\\3&0\end{vmatrix}+5\begin{vmatrix}2&1\\3&1\end{vmatrix}=0-2(-3)+5(-1)=""" + num(D) + r""".
\]
b) Se reemplaza cada columna por $\{b\}=(9,9,10)^T$:
\[
D_1=""" + num(dj[0]) + r""",\quad D_2=""" + num(dj[1]) + r""",\quad D_3=""" + num(dj[2]) + r"""
\ \Rightarrow\ x_1=\frac{D_1}{D}=""" + num(x[0]) + r""",\quad x_2=""" + num(x[1]) + r""",\quad x_3=""" + num(x[2]) + r""".
\]
c) $2(""" + num(x[1]) + ")+5(" + num(x[2]) + r""")=9$, \ $2(""" + num(x[0]) + ")+" + num(x[1]) + "+" + num(x[2]) + r"""=9$, \ $3(""" + num(x[0]) + ")+" + num(x[1]) + r"""=10$.
""")

# 4. Chapra 9.12 Gauss-Jordan
A = np.array([[2, 1, -1], [5, 2, 2], [3, 1, 1]], float); b = np.array([1, -4, 5], float)
x, t = gauss_jordan(A, b)
ej("Chapra 9.12",
r"""
Resuelva con el método de Gauss-Jordan, sin pivoteo:
\[
""" + sis(A, b) + r"""
\]
Compruebe la respuesta sustituyendo en las ecuaciones originales.
""", CH + "problema 9.12, p. 217.",
t + "\n\n" + comprobar(A, x, b))

# 5. Chapra 11.7 Cholesky diagonal
ej("Chapra 11.7",
r"""
Calcule la descomposición de Cholesky $[A]=[L][L]^T$ de
\[
[A]=\begin{bmatrix}9&0&0\\0&25&0\\0&0&4\end{bmatrix}
\]
con las fórmulas
\[
l_{ki}=\frac{a_{ki}-\sum_{j=1}^{i-1}l_{ij}l_{kj}}{l_{ii}}\ (i<k),\qquad
l_{kk}=\sqrt{a_{kk}-\sum_{j=1}^{k-1}l_{kj}^2}.
\]
¿El resultado tiene sentido?
""", CH + "problema 11.7, p. 250; ecuaciones (11.3) y (11.4).",
r"""
Todos los elementos fuera de la diagonal son cero, así que $l_{ki}=0$ para $i<k$, y
\[
l_{11}=\sqrt9=3,\qquad l_{22}=\sqrt{25}=5,\qquad l_{33}=\sqrt4=2,\qquad
[L]=\begin{bmatrix}3&0&0\\0&5&0\\0&0&2\end{bmatrix}.
\]
Tiene sentido: para una matriz diagonal con elementos positivos, $[L]$ es la diagonal de las raíces cuadradas, y $[L][L]^T=\operatorname{diag}(9,25,4)=[A]$.
""")

# 6. Chapra 9.8 Gauss simple
A98 = np.array([[10, 2, -1], [-3, -6, 2], [1, 1, 5]], float); b98 = np.array([27, -61.5, -21.5])
x, t = gauss(A98, b98)
ej("Chapra 9.8",
r"""
Resuelva por eliminación de Gauss simple (sin pivoteo), mostrando todos los pasos:
\[
""" + sis(A98, b98) + r"""
\]
Sustituya el resultado en las ecuaciones originales para comprobarlo.
""", CH + "problema 9.8, p. 217.", t + "\n\n" + comprobar(A98, x, b98))

# ------------------------------------------------------------- utilidades extra
def lu_texto(A, b, d=4):
    L, U = lu_doolittle(A); y = fwd(L, b); x = bwd(U, y); n = len(b)
    ms = ", ".join(f"$l_{{{i+1}{k+1}}}=m_{{{i+1}{k+1}}}={num(L[i,k], d)}$" for k in range(n) for i in range(k+1, n))
    t = (r"Eliminación hacia adelante (los multiplicadores se guardan en $[L]$): " + ms + ".\n"
         r"\[[L]=" + bmat(L, d) + r",\qquad [U]=" + bmat(U, d) + r".\]" + "\n"
         r"Sustitución hacia adelante $[L]\{y\}=\{b\}$: " + ", ".join(f"$y_{{{i+1}}}={num(y[i], d)}$" for i in range(n)) + ".\n\n"
         r"Sustitución hacia atrás $[U]\{x\}=\{y\}$: " + ", ".join(f"$x_{{{i+1}}}={num(x[i], d)}$" for i in range(n-1, -1, -1)) + ".")
    return L, U, x, t

def subst_texto(L, U, b, d=4, nombre="b"):
    y = fwd(L, b); x = bwd(U, y); n = len(b)
    t = (f"Con $\\{{{nombre}\\}}=(" + ", ".join(num(v, d) for v in b) + ")^T$: " + ", ".join(f"$y_{{{i+1}}}={num(y[i], d)}$" for i in range(n))
         + "; luego " + ", ".join(f"$x_{{{i+1}}}={num(x[i], d)}$" for i in range(n-1, -1, -1)) + ".")
    return x, t

def chol_texto(A, d=4):
    L = cholesky(A); n = len(A); pasos = []
    for k in range(n):
        for i in range(k):
            pasos.append(f"l_{{{k+1}{i+1}}}={num(L[k,i], d)}")
        pasos.append(f"l_{{{k+1}{k+1}}}={num(L[k,k], d)}")
    return L, "Fila por fila: $" + ",\\ ".join(pasos) + "$, de modo que\n\\[[L]=" + bmat(L, d) + ".\\]"

def chop(x, t=3):
    if x == 0: return 0.0
    e = int(np.floor(np.log10(abs(x)))) + 1
    return float(np.trunc(x / 10**e * 10**t) / 10**t * 10**e)

# ------------------------------------------------------------- BÁSICO (cont.)
# 7. Chapra 9.9 Gauss con pivoteo (intermedio)
A99 = np.array([[8, 2, -2], [10, 2, 4], [12, 2, 2]], float); b99 = np.array([-2, 4, 6], float)
x, t = gauss(A99, b99, pivot=True)
ej("Chapra 9.9",
r"""
Use la eliminación de Gauss con pivoteo parcial para resolver
\[
""" + sis(A99, b99) + r"""
\]
y compruebe las respuestas sustituyéndolas en las ecuaciones originales.
""", CH + "problema 9.9, p. 217.", t + "\n\n" + comprobar(A99, x, b99))

# 8. Chapra 9.10
A = np.array([[0, -3, 7], [1, 2, -1], [5, -2, 0]], float); b = np.array([2, 3, 2], float)
D = np.linalg.det(A); dj = cramer(A, b); x, t = gauss(A, b, pivot=True)
ej("Chapra 9.10",
r"""
Dado el sistema
\[
""" + sis(A, b) + r"""
\]
\begin{enumerate}[a)]
\item calcule el determinante;
\item use la regla de Cramer para hallar las $x$;
\item resuelva por eliminación de Gauss con pivoteo parcial;
\item sustituya los resultados en las ecuaciones originales.
\end{enumerate}
""", CH + "problema 9.10, p. 217.",
r"""
a) Por cofactores de la primera fila:
\[
D=0-(-3)\begin{vmatrix}1&-1\\5&0\end{vmatrix}+7\begin{vmatrix}1&2\\5&-2\end{vmatrix}=3(5)+7(-12)=""" + num(D) + r""".
\]
b) $D_1=""" + num(dj[0]) + r"""$, $D_2=""" + num(dj[1]) + r"""$, $D_3=""" + num(dj[2]) + r"""$, de modo que
$x_1=""" + num(dj[0]/D) + r"""$, $x_2=""" + num(dj[1]/D) + r"""$, $x_3=""" + num(dj[2]/D) + r"""$.

c) Como $a_{11}=0$, el pivoteo es obligatorio.

""" + t + "\n\nd) " + comprobar(A, x, b))

# 9. Chapra 9.11
A911 = np.array([[2, -6, -1], [-3, -1, 7], [-8, 1, -2]], float); b911 = np.array([-38, -34, -20], float)
x, t = gauss(A911, b911, pivot=True)
ej("Chapra 9.11",
r"""
Resuelva por eliminación de Gauss con pivoteo parcial, efectuando todos los pasos:
\[
""" + sis(A911, b911) + r"""
\]
Sustituya los resultados en las ecuaciones originales para comprobarlos.
""", CH + "problema 9.11, p. 217.", t + "\n\n" + comprobar(A911, x, b911))

# 10. Chapra 9.13 tres métodos
A = np.array([[1, 1, -1], [6, 2, 2], [-3, 4, 1]], float); b = np.array([-3, 2, 1], float)
x1, t1 = gauss(A, b); x2, t2 = gauss(A, b, pivot=True); x3, t3 = gauss_jordan(A, b)
ej("Chapra 9.13",
r"""
Resuelva el sistema
\[
""" + sis(A, b) + r"""
\]
por medio de a) eliminación de Gauss simple, b) eliminación de Gauss con pivoteo parcial y c) Gauss-Jordan sin pivoteo.
""", CH + "problema 9.13, p. 217.",
"a) Gauss simple:\n" + t1 + "\n\nb) Con pivoteo parcial:\n" + t2 + "\n\nc) Gauss-Jordan:\n" + t3 +
"\n\nLos tres métodos dan la misma solución. " + comprobar(A, x1, b))

# 11. Chapra 10.2 LU del sistema 9.8 con dos lados derechos
L, U, x, t = lu_texto(A98, b98)
x2, t2 = subst_texto(L, U, np.array([12, 18, -6.0]), nombre="B")
ej("Chapra 10.2",
r"""
Para el sistema
\[
""" + sis(A98, b98) + r"""
\]
\begin{enumerate}[a)]
\item obtenga la descomposición $[A]=[L][U]$ con la eliminación de Gauss simple y compruebe que $[L][U]=[A]$;
\item use la descomposición para resolver el sistema;
\item resuelva también para el lado derecho alternativo $\{B\}^T=[12\ \ 18\ \ -6]$.
\end{enumerate}
""", CH + "problema 10.2, p. 235.",
"a) " + t.split("Sustitución hacia adelante")[0] + r"Al multiplicar, $[L][U]=" + bmat(L @ U) + r"=[A]$." +
"\n\nb) Sustitución hacia adelante" + t.split("Sustitución hacia adelante")[1] +
"\n\nc) Se reutilizan $[L]$ y $[U]$; solo se repiten las sustituciones. " + t2 + "\n\n" + comprobar(A98, x2, [12, 18, -6]))

# 12. Chapra 10.3 LU e inversa
A103 = np.array([[8, 4, -1], [-2, 5, 1], [2, -1, 6]], float); b103 = np.array([11, 4, 7], float)
L, U, x, t = lu_texto(A103, b103)
Ainv = np.linalg.inv(A103)
cols = []
for j in range(3):
    e = np.zeros(3); e[j] = 1
    cols.append(", ".join(num(v, 5) for v in bwd(U, fwd(L, e))))
ej("Chapra 10.3",
r"""
\begin{enumerate}[a)]
\item Resuelva por descomposición LU sin pivoteo:
\[
""" + sis(A103, b103) + r"""
\]
\item Determine la matriz inversa usando la misma descomposición y los vectores unitarios. Compruebe que $[A][A]^{-1}=[I]$.
\end{enumerate}
""", CH + "problema 10.3, p. 235 (inciso b adaptado).",
"a) " + t + "\n\n" + comprobar(A103, x, b103) +
r"""

b) Cada columna de $[A]^{-1}$ se obtiene resolviendo $[L][U]\{x\}=\{e_j\}$:
\[
\begin{gathered}\text{col. }1=(""" + cols[0] + r"""),\\ \text{col. }2=(""" + cols[1] + r"""),\\ \text{col. }3=(""" + cols[2] + r""").\end{gathered}
\]
\[
[A]^{-1}=""" + bmat(Ainv, 5) + r""",\qquad [A][A]^{-1}=[I]\ \text{(hasta el redondeo)}.
\]
Además $[A]^{-1}\{b\}=""" + vec(Ainv @ b103) + r"""$ coincide con a).
""")

# 13. Chapra 10.7 Crout
A = np.array([[2, -5, 1], [-1, 3, -1], [3, -4, 2]], float); b = np.array([12, -8, 16], float)
L, U = crout(A); y = fwd(L, b); x = bwd(U, y)
ej("Chapra 10.7",
r"""
Resuelva por descomposición de Crout ($[U]$ con unos en la diagonal):
\[
""" + sis(A, b) + r"""
\]
Compruebe el resultado.
""", CH + "problema 10.7, p. 235.",
r"""
En Crout se alterna: una columna de $[L]$ ($l_{ij}=a_{ij}-\sum_{k<j}l_{ik}u_{kj}$) y una fila de $[U]$ ($u_{jk}=(a_{jk}-\sum_{i<j}l_{ji}u_{ik})/l_{jj}$).
\[
[L]=""" + bmat(L) + r""",\qquad [U]=""" + bmat(U) + r""".
\]
$[L]\{y\}=\{b\}$: """ + ", ".join(f"$y_{{{i+1}}}={num(y[i])}$" for i in range(3)) + r""".

$[U]\{x\}=\{y\}$: """ + ", ".join(f"$x_{{{i+1}}}={num(x[i])}$" for i in range(2, -1, -1)) + ".\n\n" + comprobar(A, x, b))

# 14. Chapra 10.9 + 10.11 LU y determinante
A = np.array([[3, -2, 1], [2, 6, -4], [-1, -2, 5]], float); b = np.array([-10, 44, -26], float)
L, U, x, t = lu_texto(A, b)
ej("Chapra 10.9 y 10.11",
r"""
\begin{enumerate}[a)]
\item Resuelva con descomposición LU:
\[
""" + sis(A, b) + r"""
\]
\item Use $[U]$ para calcular el determinante de $[A]$ y compruébelo por cofactores.
\end{enumerate}
""", CH + "problemas 10.9 y 10.11, p. 235.",
"a) " + t + "\n\n" + comprobar(A, x, b) +
r"""

b) Como $\det[L]=1$, $\det[A]=u_{11}u_{22}u_{33}=""" + "(".rstrip("(") + num(U[0,0]) + r"""\cdot""" + num(U[1,1]) + r"""\cdot""" + num(U[2,2]) + "=" + num(np.prod(np.diag(U))) + r"""$.
Por cofactores: $3(30-8)+2(10-4)+1(-4+6)=66+12+2=80$.
""")

# 15. Chapra 11.6 Cholesky
A116 = np.array([[8, 20, 15], [20, 80, 50], [15, 50, 60]], float); b116 = np.array([100, 250, 100], float)
L, tl = chol_texto(A116)
y = fwd(L, b116); x = bwd(L.T, y)
ej("Chapra 11.6",
r"""
Realice a mano la descomposición de Cholesky de la matriz simétrica del sistema
\[
""" + bmat(A116) + r"""\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix}=""" + vec(b116) + r"""
\]
y úsela para resolverlo.
""", CH + "problema 11.6, p. 250.",
r"""
Fórmulas: $l_{ki}=\dfrac{a_{ki}-\sum_{j<i}l_{ij}l_{kj}}{l_{ii}}$ para $i<k$ y $l_{kk}=\sqrt{a_{kk}-\sum_{j<k}l_{kj}^2}$.

""" + tl + r"""

Por ejemplo, $l_{11}=\sqrt8=""" + num(L[0,0]) + r"""$, $l_{21}=20/""" + num(L[0,0]) + "=" + num(L[1,0]) + r"""$, $l_{22}=\sqrt{80-""" + num(L[1,0]**2) + "}=" + num(L[1,1]) + r"""$.

$[L]\{y\}=\{b\}$: """ + ", ".join(f"$y_{{{i+1}}}={num(y[i])}$" for i in range(3)) + r"""; \ $[L]^T\{x\}=\{y\}$: """ + ", ".join(f"$x_{{{i+1}}}={num(x[i])}$" for i in range(2, -1, -1)) + ".\n\n" + comprobar(A116, x, b116))

# 16. Burden 6.2 #1a intercambios
A = np.array([[1, -5, 1], [10, 0, 20], [5, 0, -1]], float); b = np.array([7, 6, 4], float)
x, t = gauss(A, b)
ej("Burden 6.2 1a",
r"""
Determine qué intercambios de filas se necesitan para resolver por eliminación de Gauss \emph{simple} (solo se intercambia cuando el pivote es cero)
\[
""" + sis(A, b) + r"""
\]
y halle la solución. ¿Qué intercambios haría el pivoteo parcial?
""", BU + "ejercicio 1a del conjunto 6.2, p. 379 (adaptado).",
r"""
Primer paso: $a_{11}=1\ne0$, no hay intercambio. $m_{21}=10$, $m_{31}=5$:
\[
""" + aug(np.array([[1, -5, 1], [0, 50, 10], [0, 25, -6]], float), np.array([7, -64, -31.0])) + r"""
\]
Segundo paso: el pivote $50\ne0$, tampoco hay intercambio; $m_{32}=0.5$ y la última fila queda $-11x_3=1$.

""" + t.split("\n\n")[-1] + r"""

Con eliminación simple no se requiere ningún intercambio. Con pivoteo parcial basta un intercambio, $R_1\leftrightarrow R_2$ (el mayor $|a_{i1}|$ es 10); después de eliminar, el elemento $(3,2)$ ya es cero y no hace falta otro. Ambas rutas dan la misma solución. """ + comprobar(A, x, b))

# ------------------------------------------------------------- AVANZADO
# 17. Chapra 9.5
A = np.array([[-1.1, 10], [-2, 17.4]]); b = np.array([120, 174.0])
D = np.linalg.det(A); x = np.linalg.solve(A, b)
ej("Chapra 9.5",
r"""
Dado el sistema
\[
-1.1x_1+10x_2=120,\qquad -2x_1+17.4x_2=174:
\]
\begin{enumerate}[a)]
\item resuélvalo gráficamente y compruebe sustituyendo;
\item con base en la gráfica, ¿qué espera de la condición del sistema?
\item calcule el determinante;
\item resuelva por eliminación de incógnitas.
\end{enumerate}
""", CH + "problema 9.5, p. 217.",
r"""
a) Despejando $x_2$: $x_2=12+0.11x_1$ y $x_2=10+0.114943x_1$. Las rectas se cortan en $x_1\approx""" + num(x[0], 2) + r"""$, $x_2\approx""" + num(x[1], 2) + r"""$.

b) Las pendientes ($0.11$ y $0.1149$) son casi iguales: las rectas son casi paralelas y el punto de corte es difícil de ubicar. Se espera un sistema mal condicionado.

c) $D=(-1.1)(17.4)-(10)(-2)=-19.14+20=""" + num(D) + r"""$. Al normalizar cada fila por su mayor coeficiente ($10$ y $17.4$), $D=(-0.11)(1)-(1)(-0.114943)=""" + num(-0.11 + 2/17.4, 5) + r"""$, muy cercano a cero: confirma el mal condicionamiento.

d) Por eliminación (Cramer):
\[
x_1=\frac{120(17.4)-10(174)}{0.86}=\frac{348}{0.86}=""" + num(x[0]) + r""",\]\[
x_2=\frac{-1.1(174)-(-2)(120)}{0.86}=\frac{48.6}{0.86}=""" + num(x[1]) + r""".
\]
Comprobación: $-1.1(""" + num(x[0]) + ")+10(" + num(x[1]) + r""")\approx120$.
""")

# 18. Chapra 9.7
A = np.array([[0.5, -1], [1.02, -2]]); b = np.array([-9.5, -18.8])
x = np.linalg.solve(A, b); A2 = A.copy(); A2[0, 0] = 0.52; x2 = np.linalg.solve(A2, b)
ej("Chapra 9.7",
r"""
Dadas las ecuaciones
\[
0.5x_1-x_2=-9.5,\qquad 1.02x_1-2x_2=-18.8:
\]
\begin{enumerate}[a)]
\item resuelva gráficamente;
\item calcule el determinante;
\item con base en a) y b), ¿qué espera de la condición del sistema?
\item resuelva por eliminación de incógnitas;
\item resuelva de nuevo cambiando ligeramente $a_{11}$ a $0.52$ e interprete.
\end{enumerate}
""", CH + "problema 9.7, p. 217.",
r"""
a) $x_2=0.5x_1+9.5$ y $x_2=0.51x_1+9.4$: rectas casi paralelas que se cortan en $(""" + num(x[0]) + "," + num(x[1]) + r""")$.

b) $D=0.5(-2)-(-1)(1.02)=""" + num(np.linalg.det(A)) + r"""$.

c) Pendientes casi iguales y determinante pequeño frente a los coeficientes: sistema mal condicionado.

d) $x_1=\dfrac{(-9.5)(-2)-(-1)(-18.8)}{0.02}=\dfrac{0.2}{0.02}=""" + num(x[0]) + r"""$, \ $x_2=\dfrac{0.5(-18.8)-1.02(-9.5)}{0.02}=\dfrac{0.29}{0.02}=""" + num(x[1]) + r"""$.

e) Con $a_{11}=0.52$: $D=0.52(-2)+1.02=""" + num(np.linalg.det(A2)) + r"""$, y
$x_1=0.2/(-0.02)=""" + num(x2[0]) + r"""$, $x_2=\dfrac{0.52(-18.8)+1.02(9.5)}{-0.02}=""" + num(x2[1]) + r"""$.

Un cambio de 4\,\% en un coeficiente cambia la solución de $(10,14.5)$ a $(-10,4.3)$: así se manifiesta el mal condicionamiento.
""")

# 19. Burden 6.2 #9a y #13a: aritmética de 3 cifras con corte
def gauss2_chop(A, b, piv):
    A = [list(r) for r in A]; b = list(b); s = []
    if piv and abs(A[1][0]) > abs(A[0][0]):
        A[0], A[1] = A[1], A[0]; b[0], b[1] = b[1], b[0]; s.append("se intercambian las filas")
    m = chop(A[1][0] / A[0][0]); p1 = chop(m * A[0][1]); a22 = chop(A[1][1] - p1)
    p2 = chop(m * b[0]); b2 = chop(b[1] - p2)
    x2 = chop(b2 / a22); q = chop(A[0][1] * x2); r = chop(b[0] - q); x1 = chop(r / A[0][0])
    return dict(m=m, p1=p1, a22=a22, p2=p2, b2=b2, x2=x2, q=q, r=r, x1=x1, A=A, b=b)
A = [[0.03, 58.9], [5.31, -6.10]]; b = [59.2, 47.0]
s1 = gauss2_chop(A, b, False); s2 = gauss2_chop(A, b, True)
def g(v): return f"{v:.6g}"
def gp(v): return g(v) if v >= 0 else f"({g(v)})"
def pasos(s):
    A, b = s["A"], s["b"]
    return (rf"$m=\mathrm{{fl}}({g(A[1][0])}/{g(A[0][0])})={g(s['m'])}$; "
            rf"$a_{{22}}'=\mathrm{{fl}}({g(A[1][1])}-\mathrm{{fl}}({g(s['m'])}\cdot{gp(A[0][1])}))=\mathrm{{fl}}({g(A[1][1])}-{gp(s['p1'])})={g(s['a22'])}$; "
            rf"$b_2'=\mathrm{{fl}}({g(b[1])}-{g(s['p2'])})={g(s['b2'])}$. "
            rf"Entonces $x_2=\mathrm{{fl}}({g(s['b2'])}/{gp(s['a22'])})={g(s['x2'])}$ y "
            rf"$x_1=\mathrm{{fl}}\big(({g(b[0])}-{gp(s['q'])})/{g(A[0][0])}\big)={g(s['x1'])}$.")
ej("Burden 6.2 9a y 13a",
r"""
Resuelva con aritmética de tres cifras significativas \emph{con corte} (cada operación se trunca a tres cifras):
\[
0.03x_1+58.9x_2=59.2,\qquad 5.31x_1-6.10x_2=47.0
\]
\begin{enumerate}[a)]
\item por eliminación de Gauss simple;
\item por eliminación de Gauss con pivoteo parcial.
\end{enumerate}
Compare con la solución exacta $(10,\,1)$ y explique la diferencia.
""", BU + "ejercicios 9a (p. 380) y 13a (p. 381) del conjunto 6.2.",
r"""
a) Sin pivoteo: """ + pasos(s1) + r"""

Resultado $(""" + g(s1["x1"]) + ", " + g(s1["x2"]) + r""")$: $x_1$ tiene un error de 200\,\%.

b) Con pivoteo, como $|5.31|>|0.03|$, primero se intercambian las filas. """ + pasos(s2) + r"""

Resultado $(""" + g(s2["x1"]) + ", " + g(s2["x2"]) + r""")$, igual a la solución exacta.

Explicación: el pivote $0.03$ es muy pequeño, el multiplicador $177$ es grande y al restar $177\cdot58.9$ se pierde la información de $-6.10$ y de $47.0$. El pequeño error en $x_2$ se amplifica al dividir entre $0.03$ en la sustitución hacia atrás. Con pivoteo, $|m|<1$ y el error no crece.
""")

# 20. Burden 7.5 #1b, #1d y #3b, #3d números de condición
Ab = np.array([[3.9, 1.6], [6.8, 2.9]]); Ad = np.array([[1.003, 58.09], [5.550, 321.8]])
def kinf(A): return np.linalg.norm(A, np.inf) * np.linalg.norm(np.linalg.inv(A), np.inf)
xb = np.array([1, 1.]); xtb = np.array([0.98, 1.1]); bb = Ab @ xb
xd = np.array([10, 1.]); xtd = np.array([-10, 1.]); bd = np.array([68.12, 377.3])
def info(A, x, xt, b):
    r = b - A @ xt
    return np.linalg.norm(x - xt, np.inf), kinf(A) * np.linalg.norm(r, np.inf) / np.linalg.norm(A, np.inf), r
eb, cb, rb = info(Ab, xb, xtb, bb); ed, cd, rd = info(Ad, xd, xtd, bd)
ej("Burden 7.5 1 y 3",
r"""
\begin{enumerate}[a)]
\item Calcule el número de condición $K_\infty(A)=\|A\|_\infty\|A^{-1}\|_\infty$ de
\[
A_1=\begin{bmatrix}3.9&1.6\\6.8&2.9\end{bmatrix},\qquad A_2=\begin{bmatrix}1.003&58.09\\5.550&321.8\end{bmatrix}.
\]
\item El sistema $A_1x=b_1$, con $b_1=(5.5,\,9.7)^T$, tiene solución $x=(1,1)^T$ y una aproximación $\tilde x=(0.98,\,1.1)^T$. El sistema $A_2x=(68.12,\,377.3)^T$ tiene solución $x=(10,1)^T$ y una aproximación $\tilde x=(-10,1)^T$.
Para cada caso calcule $\|x-\tilde x\|_\infty$ y la cota $K_\infty(A)\dfrac{\|b-A\tilde x\|_\infty}{\|A\|_\infty}$. ¿Qué concluye?
\end{enumerate}
""", BU + "ejercicios 1b, 1d (p. 476) y 3b, 3d (pp. 476--477) del conjunto 7.5.",
r"""
a) Para $A_1$: $\det=3.9(2.9)-1.6(6.8)=0.43$, \ $A_1^{-1}=\dfrac1{0.43}\begin{bmatrix}2.9&-1.6\\-6.8&3.9\end{bmatrix}$,
$\|A_1\|_\infty=9.7$, $\|A_1^{-1}\|_\infty=10.7/0.43=""" + num(np.linalg.norm(np.linalg.inv(Ab), np.inf)) + r"""$, de modo que $K_\infty(A_1)=""" + num(kinf(Ab), 2) + r"""$.

Para $A_2$: $\det=""" + sig(np.linalg.det(Ad), 4) + r"""$, $\|A_2\|_\infty=""" + num(np.linalg.norm(Ad, np.inf)) + r"""$, $\|A_2^{-1}\|_\infty=""" + num(np.linalg.norm(np.linalg.inv(Ad), np.inf), 2) + r"""$, \ $K_\infty(A_2)=""" + sig(kinf(Ad), 4) + r"""$.

b) Caso $A_1$: $b-A\tilde x=(""" + num(rb[0]) + ", " + num(rb[1]) + r""")^T$; $\|x-\tilde x\|_\infty=""" + num(eb) + r"""$ y la cota vale $""" + num(cb) + r"""$.

Caso $A_2$: $b-A\tilde x=(""" + num(rd[0]) + ", " + num(rd[1]) + r""")^T$; $\|x-\tilde x\|_\infty=""" + num(ed) + r"""$ y la cota vale $""" + num(cd, 2) + r"""$.

En ambos casos la cota es mayor o igual que el error real, como garantiza $\|x-\tilde x\|_\infty\le K_\infty(A)\|b-A\tilde x\|_\infty/\|A\|_\infty$. Con $A_1$ ($K\approx241$) la cota es útil: $3.8$ frente a un error de $0.1$. Con $A_2$ ($K\approx3.4\times10^5$) la cota es inútil y el residuo no informa sobre el error: $\tilde x=(-10,1)$ tiene el signo de $x_1$ cambiado y, aun así, el residuo $111$ es pequeño frente a $\|b\|_\infty=377.3$. Cuanto mayor es $K(A)$, menos se puede confiar en el residuo para juzgar una solución.
""")

# 21. Normas y condición de la matriz de 10.3
nf = np.linalg.norm(A103, 'fro'); n1 = np.linalg.norm(A103, 1); ninf = np.linalg.norm(A103, np.inf)
Ai = np.linalg.inv(A103)
ej("Chapra 10.3 normas",
r"""
Para la matriz
\[
[A]=""" + bmat(A103) + r""",\qquad [A]^{-1}=""" + bmat(Ai, 5) + r"""
\]
\begin{enumerate}[a)]
\item calcule las normas de Frobenius, de suma de columnas ($\|A\|_1$) y de suma de filas ($\|A\|_\infty$);
\item calcule $\operatorname{Cond}[A]=\|A\|_\infty\|A^{-1}\|_\infty$;
\item si los datos tienen 7 cifras significativas, ¿cuántas cifras se pueden perder por el redondeo?
\end{enumerate}
""", CH + "matriz del problema 10.3 (p. 235); normas y número de condición, sección 10.3 (pp. 230--233).",
r"""
a) $\|A\|_e=\sqrt{\sum a_{ij}^2}=\sqrt{""" + num(nf**2) + "}=" + num(nf) + r"""$.

Sumas de columnas: $8+2+2=12$, $4+5+1=10$, $1+1+6=8$, así que $\|A\|_1=""" + num(n1) + r"""$.

Sumas de filas: $13$, $8$, $9$, así que $\|A\|_\infty=""" + num(ninf) + r"""$.

b) Sumas de filas de $[A]^{-1}$: """ + ", ".join(num(v, 5) for v in abs(Ai).sum(1)) + r""". Entonces $\|A^{-1}\|_\infty=""" + num(np.linalg.norm(Ai, np.inf), 5) + r"""$ y
$\operatorname{Cond}[A]=13\times""" + num(np.linalg.norm(Ai, np.inf), 5) + "=" + num(kinf(A103), 3) + r"""$.

c) Se pierden unas $\log_{10}(""" + num(kinf(A103), 3) + ")=" + num(np.log10(kinf(A103)), 2) + r"""$ cifras: quedan unas $7-""" + num(np.log10(kinf(A103)), 2) + r"""\approx""" + num(7 - np.log10(kinf(A103)), 1) + r"""$ cifras confiables. La matriz está bien condicionada (es diagonalmente dominante).
""")

# 22. Chapra 11.16a
A = np.array([[1, 4, 9], [4, 9, 16], [9, 16, 25.]]); b = np.array([14, 29, 50.])
x = np.linalg.solve(A, b); Ai = np.linalg.inv(A)
ej("Chapra 11.16a",
r"""
Para el sistema
\[
""" + bmat(A) + r"""\begin{bmatrix}x_1\\x_2\\x_3\end{bmatrix}=""" + vec(b) + r"""
\]
obtenga la solución, la inversa y el número de condición (sin escalar) con la norma de suma de filas. La solución exacta es $x_1=x_2=x_3=1$. Interprete el número de condición.
""", CH + "problema 11.16a, p. 251.",
r"""
Por eliminación de Gauss (o con \texttt{numpy.linalg.solve}): $x=(""" + ", ".join(num(v, 6) for v in x) + r""")$.

Inversa (calculada columna por columna o con \texttt{numpy.linalg.inv}):
\[
[A]^{-1}=""" + bmat(Ai, 4) + r"""=\frac18\begin{bmatrix}31&-44&17\\-44&56&-20\\17&-20&7\end{bmatrix}.
\]
$\|A\|_\infty=9+16+25=50$; $\|A^{-1}\|_\infty=(44+56+20)/8=15$; \ $\operatorname{Cond}[A]=""" + num(kinf(A)) + r"""$.

Se pierden unas $\log_{10}750\approx2.9$ cifras. En doble precisión (unas 16 cifras) la solución sigue siendo excelente, pero con 4 cifras de trabajo solo quedaría una confiable.
""")

# ------------------------------------------------------------- CÓDIGO
BANCO = "U3-sistemas-directos"
def codigo(f):
    return r"\VerbatimInput[fontsize=\small,frame=single]{\RaizBanco bancos/" + BANCO + "/codigo/" + f + "}"

# 23. Thomas
e_, f_, r_, xT = thomas([0, -1, -1, -1], [2.04] * 4, [-1, -1, -1, 0], [40.8, 0.8, 0.8, 200.8])
ej("Chapra 11.24",
r"""
Escriba en Python una función \texttt{thomas(e, f, g, r)} que resuelva un sistema tridiagonal con el algoritmo de Thomas (descomposición, sustitución hacia adelante y hacia atrás). Pruébela con el sistema de la barra calentada
\[
\begin{bmatrix}2.04&-1&&\\-1&2.04&-1&\\&-1&2.04&-1\\&&-1&2.04\end{bmatrix}
\begin{bmatrix}T_1\\T_2\\T_3\\T_4\end{bmatrix}=\begin{bmatrix}40.8\\0.8\\0.8\\200.8\end{bmatrix}.
\]
¿Cuántas operaciones requiere frente a la eliminación de Gauss completa?
""", CH + "problema 11.24, p. 252; datos del ejemplo 11.1, p. 238.",
codigo("U3-thomas.py") + r"""
Salida: $T=(""" + ", ".join(num(v, 3) for v in xT) + r""")$, igual que el ejemplo 11.1.

Después de la descomposición, $f=(""" + ", ".join(num(v, 3) for v in f_) + r""")$; \ $e=(\,\cdot\,, """ + ", ".join(num(v, 3) for v in e_[1:]) + r""")$.

El algoritmo hace del orden de $8n$ operaciones (proporcional a $n$), mientras que Gauss completo hace del orden de $2n^3/3$: para $n=1000$, unas $8\times10^3$ frente a $7\times10^8$.
""")

# 24. Cholesky
Lc = cholesky([[6, 15, 55], [15, 55, 225], [55, 225, 979]])
ej("Chapra 11.25",
r"""
Escriba en Python una función que calcule la descomposición de Cholesky $[A]=[L][L]^T$ de una matriz simétrica y que avise si la matriz no es definida positiva. Pruébela con
\[
[A]=\begin{bmatrix}6&15&55\\15&55&225\\55&225&979\end{bmatrix}
\]
y compruebe que $[L][L]^T=[A]$.
""", CH + "problema 11.25, p. 252; datos del ejemplo 11.2, p. 240.",
codigo("U3-cholesky.py") + r"""
\[
[L]=""" + bmat(Lc) + r""",
\]
que coincide con el ejemplo 11.2; la diferencia $\max|LL^T-A|$ es del orden de $10^{-15}$ (redondeo). Si en algún paso el radicando es $\le0$, la matriz no es definida positiva y el método no aplica.
""")

# 25. Gauss con pivoteo
ej("Chapra 9.18",
r"""
Escriba en Python una función \texttt{gauss\_pivoteo(A, b)} que resuelva $[A]\{x\}=\{b\}$ por eliminación de Gauss con pivoteo parcial, y que detecte una matriz singular. Pruébela con
\[
x_1+2x_2-x_3=2,\qquad 5x_1+2x_2+2x_3=9,\qquad -3x_1+5x_2-x_3=1,
\]
cuya solución es $x_1=x_2=x_3=1$. Compare con \texttt{numpy.linalg.solve}.
""", CH + "problema 9.18, p. 218.",
codigo("U3-gauss-pivoteo.py") + r"""
Salida: \texttt{x = [1. 1. 1.]}, igual a \texttt{numpy}.

En el primer paso el pivote es $5$ (fila 2) y se intercambian las filas 1 y 2. Si en algún paso todos los candidatos a pivote son cero, la matriz es singular y la función lo informa.
""")

# 26. Pentadiagonal
A5 = np.array([[8, -2, -1, 0, 0], [-2, 9, -4, -1, 0], [-1, -3, 7, -1, -2], [0, -4, -2, 12, -5], [0, 0, -7, -3, 15]], float)
r5 = np.array([5, 2, 1, 1, 5.]); x5 = np.linalg.solve(A5, r5)
ej("Chapra 11.28",
r"""
Un sistema pentadiagonal tiene a lo sumo dos elementos no nulos a cada lado de la diagonal. Escriba en Python una función que lo resuelva sin pivoteo, recorriendo solo la banda (como el algoritmo de Thomas para tridiagonales). Pruébela con
\[
""" + bmat(A5) + r"""\{x\}=""" + vec(r5) + r""".
\]
""", CH + "problema 11.28, p. 252.",
codigo("U3-pentadiagonal.py") + r"""
Salida: $x=(""" + ", ".join(num(v, 6) for v in x5) + r""")$, igual a \texttt{numpy}.

En cada paso se eliminan solo las dos filas de abajo y en cada fila solo se actualizan tres columnas, así que el costo crece como $n$ y no como $n^3$.
""")

# 27. Hilbert
ej("Chapra 11.19",
r"""
Con Python, calcule el número de condición espectral ($\texttt{numpy.linalg.cond}$) de la matriz de Hilbert de orden 10, $h_{ij}=1/(i+j-1)$. ¿Cuántas cifras se espera perder por el mal condicionamiento?
Resuelva $[H]\{x\}=\{b\}$ con $b_i=\sum_j h_{ij}$, de modo que la solución exacta es $x_i=1$, y compare el error obtenido con lo esperado.
""", CH + "problema 11.19, p. 251.",
codigo("U3-hilbert.py") + r"""
Salida (los últimos dígitos pueden variar según el equipo): $\operatorname{cond}_2(H)\approx1.6\times10^{13}$, así que se pueden perder unas $13$ de las $\approx16$ cifras de la doble precisión. El error máximo obtenido es del orden de $10^{-4}$ (unas 3 o 4 cifras correctas), coherente con esa predicción.
""")

# ------------------------------------------------------------- APLICACIÓN
# 28. Chapra 9.14 cinco paracaidistas
m = np.array([55, 75, 60, 75, 90.]); c = np.array([10, 12, 15, 16, 10.]); v = 9; gr = 9.8
# incógnitas: a, T1..T4
M = np.zeros((5, 5)); rhs = np.zeros(5)
for i in range(5):
    M[i, 0] = m[i]
    if i < 4: M[i, i + 1] = 1      # -T_i pasa al lado izquierdo como +T_i
    if i > 0: M[i, i] = -1         # +T_{i-1} pasa como -T_{i-1}
    rhs[i] = m[i] * gr - c[i] * v
sol = np.linalg.solve(M, rhs)
ej("Chapra 9.14",
r"""
Cinco paracaidistas unidos por cuerdas ligeras caen en formación vertical a $v=9$~m/s. El paracaidista 1 es el de abajo y el 5 el de arriba; $T_i$ es la tensión de la cuerda entre los paracaidistas $i$ e $i+1$. Con la segunda ley de Newton,
\[
m_1g-T_1-c_1v=m_1a,\qquad m_ig+T_{i-1}-T_i-c_iv=m_ia\ (i=2,3,4),\qquad m_5g+T_4-c_5v=m_5a,
\]
con $g=9.8$~m/s$^2$ y
\begin{center}\small
\begin{tabular}{cccccc}\hline Paracaidista & 1&2&3&4&5\\ \hline Masa (kg) & 55&75&60&75&90\\ Arrastre (kg/s) & 10&12&15&16&10\\ \hline\end{tabular}
\end{center}
plantee el sistema de 5 ecuaciones con incógnitas $a,T_1,\dots,T_4$ y resuélvalo.
""", CH + "problema 9.14, p. 217; modelo del ejemplo 9.11, pp. 210--211.",
r"""
Pasando las incógnitas a la izquierda ($m_ia+T_i-T_{i-1}=m_ig-c_iv$):
\[
""" + bmat(M) + r"""\begin{bmatrix}a\\T_1\\T_2\\T_3\\T_4\end{bmatrix}=""" + vec(rhs) + r""".
\]
Al sumar las cinco ecuaciones las tensiones se cancelan:
\[
a=\dfrac{g\sum m_i-v\sum c_i}{\sum m_i}=\dfrac{9.8(355)-9(63)}{355}=""" + num(sol[0]) + r"""\ \text{m/s}^2.
\] Luego, empezando por el paracaidista 1, $T_1=m_1(g-a)-c_1v$, $T_2=T_1+m_2(g-a)-c_2v$, etc.:
\[
a=""" + num(sol[0]) + r"""\ \text{m/s}^2,\quad T_1=""" + num(sol[1]) + r""",\quad T_2=""" + num(sol[2]) + r""",\quad T_3=""" + num(sol[3]) + r""",\quad T_4=""" + num(sol[4]) + r"""\ \text{N}.
\]
(Gauss sobre la matriz da lo mismo.) Interpretación: $T_1$, $T_3$ y $T_4$ salen negativas. El modelo supone cuerdas tensas; un valor negativo significa que la cuerda tendría que \emph{empujar}, cosa que una cuerda no puede hacer. Con estos datos, a 9~m/s esas cuerdas estarían flojas y el modelo de cuerdas tensas deja de ser válido. El sistema está bien resuelto: lo que falla es una hipótesis física, y por eso siempre hay que interpretar los resultados.
""")

# 29. Chapra 10.8 reactores
Ar = np.array([[15, -3, -1], [-3, 18, -6], [-4, -1, 12.]]); br = np.array([3800, 1200, 2350.])
Ari = np.linalg.inv(Ar); cr = Ari @ br
ej("Chapra 10.8",
r"""
Las concentraciones $c_i$ (g/m$^3$) de tres reactores acoplados cumplen
\[
15c_1-3c_2-c_3=3800,\qquad -3c_1+18c_2-6c_3=1200,\qquad -4c_1-c_2+12c_3=2350,
\]
donde los lados derechos son las masas que entran a cada reactor (g/día).
\begin{enumerate}[a)]
\item Determine la matriz inversa.
\item Use la inversa para hallar las concentraciones.
\item ¿Cuánto debe aumentar la entrada al reactor 3 para que la concentración del reactor 1 suba 10 g/m$^3$?
\item ¿Cuánto bajaría la concentración del reactor 3 si las entradas a los reactores 1 y 2 se redujeran en 500 y 250 g/día?
\end{enumerate}
""", CH + "problema 10.8, p. 235.",
r"""
a) Por LU y vectores unitarios:
\[
[A]^{-1}=""" + bmat(Ari, 6) + r""".
\]
b) $\{c\}=[A]^{-1}\{b\}=(""" + ", ".join(num(v, 2) for v in cr) + r""")$ g/m$^3$.

c) $\Delta c_1=a^{-1}_{13}\,\Delta W_3$, así que $\Delta W_3=10/""" + num(Ari[0, 2], 6) + "=" + num(10 / Ari[0, 2], 1) + r"""$ g/día.

d) $\Delta c_3=a^{-1}_{31}(-500)+a^{-1}_{32}(-250)=""" + num(Ari[2, 0], 6) + "(-500)+" + num(Ari[2, 1], 6) + "(-250)=" + num(-500 * Ari[2, 0] - 250 * Ari[2, 1], 2) + r"""$ g/m$^3$.

Cada elemento $a^{-1}_{ij}$ es la respuesta del reactor $i$ a una unidad de carga en el reactor $j$.
""")

# 30. Chapra 11.18 compañía de electrónica
Ae = np.array([[4, 3, 2], [1, 3, 1], [2, 1, 3.]]); be = np.array([960, 510, 610.])
xe = np.linalg.solve(Ae, be)
ej("Chapra 11.18",
r"""
Una empresa de electrónica fabrica transistores, resistores y chips. Cada transistor requiere 4 unidades de cobre, 1 de zinc y 2 de vidrio; cada resistor, 3, 3 y 1; y cada chip, 2, 1 y 3. Una semana se dispone de 960 unidades de cobre, 510 de zinc y 610 de vidrio. Plantee el sistema y determine cuántos transistores, resistores y chips se deben fabricar (resuelva por eliminación de Gauss y compruebe con \texttt{numpy.linalg.solve}).
""", CH + "problema 11.18, p. 251.",
r"""
Con $x_1,x_2,x_3$ = transistores, resistores y chips (una ecuación por material):
\[
4x_1+3x_2+2x_3=960,\qquad x_1+3x_2+x_3=510,\qquad 2x_1+x_2+3x_3=610.
\]
""" + gauss(Ae, be)[1] + r"""

Se fabrican $""" + num(xe[0]) + r"""$ transistores, $""" + num(xe[1]) + r"""$ resistores y $""" + num(xe[2]) + r"""$ chips. """ + comprobar(Ae, xe, be))

# 31. Chapra 12.13 canteras
Aq = np.array([[0.52, 0.20, 0.25], [0.30, 0.50, 0.20], [0.18, 0.30, 0.55]]); bq = np.array([4800, 5800, 5690.])
xq = np.linalg.solve(Aq, bq)
ej("Chapra 12.13",
r"""
Un ingeniero civil necesita 4800, 5800 y 5690 m$^3$ de arena, grava fina y grava gruesa. Hay tres canteras con la composición siguiente:
\begin{center}\small
\begin{tabular}{lccc}\hline & Arena (\%) & Grava fina (\%) & Grava gruesa (\%)\\ \hline
Cantera 1 & 52 & 30 & 18\\ Cantera 2 & 20 & 50 & 30\\ Cantera 3 & 25 & 20 & 55\\ \hline\end{tabular}
\end{center}
¿Cuántos metros cúbicos se deben extraer de cada cantera? Resuelva por eliminación de Gauss con pivoteo parcial.
""", CH + "problema 12.13, p. 263.",
r"""
Con $x_j$ = m$^3$ extraídos de la cantera $j$, cada material da una ecuación (las columnas son las canteras):
\[
""" + sis(Aq, bq) + r"""
\]
""" + gauss(Aq, bq, pivot=True)[1] + r"""

Se extraen aproximadamente $""" + num(xq[0], 1) + r"""$, $""" + num(xq[1], 1) + r"""$ y $""" + num(xq[2], 1) + r"""$ m$^3$ de las canteras 1, 2 y 3. """ + comprobar(Aq, xq, bq) + r"""

Error frecuente: armar la matriz con las filas de la tabla (canteras) en vez de sus columnas.
""")

# 32. Chapra 12.26 componentes
Ac = np.array([[15, 17, 19], [0.30, 0.40, 0.55], [1.0, 1.2, 1.5]]); bc = np.array([3880, 95, 282.])
xc = np.linalg.solve(Ac, bc)
ej("Chapra 12.26",
r"""
Se producen tres tipos de componentes eléctricos con metal, plástico y caucho:
\begin{center}\small
\begin{tabular}{cccc}\hline Componente & Metal (g) & Plástico (g) & Caucho (g)\\ \hline 1 & 15 & 0.30 & 1.0\\ 2 & 17 & 0.40 & 1.2\\ 3 & 19 & 0.55 & 1.5\\ \hline\end{tabular}
\end{center}
Si cada día hay 3.88, 0.095 y 0.282 kg de metal, plástico y caucho, ¿cuántos componentes de cada tipo se pueden producir por día?
""", CH + "problema 12.26, pp. 265--266.",
r"""
Se pasan los kilogramos a gramos (3880, 95 y 282 g) y se escribe una ecuación por material:
\[
""" + sis(Ac, bc) + r"""
\]
""" + gauss(Ac, bc, pivot=True)[1] + r"""

Se producen $""" + num(xc[0]) + r"""$, $""" + num(xc[1]) + r"""$ y $""" + num(xc[2]) + r"""$ componentes de los tipos 1, 2 y 3. """ + comprobar(Ac, xc, bc) + r"""

Si no se convierten las unidades, el sistema mezcla kg con g y el resultado sale mil veces menor.
""")

# 33. Chapra 12.30 circuito
Ai3 = np.array([[60, -40, 0], [-40, 150, -100], [0, -100, 130.]]); bi3 = np.array([200, 0, 230.])
L, U, xi3, t = lu_texto(Ai3, bi3)
ej("Chapra 12.30",
r"""
Al aplicar la ley de mallas a un circuito se obtuvo
\[
60I_1-40I_2=200,\qquad -40I_1+150I_2-100I_3=0,\qquad -100I_2+130I_3=230
\]
(corrientes en A). Halle $I_1$, $I_2$ e $I_3$ por descomposición LU. ¿Qué estructura tiene la matriz y qué método especial podría usarse?
""", CH + "problema 12.30, p. 266.",
t + "\n\n" + comprobar(Ai3, xi3, bi3) + r"""

La matriz es tridiagonal y simétrica: también sirven el algoritmo de Thomas y la descomposición de Cholesky (es definida positiva).
""")

# ------------------------------------------------------------- SALIDA
import os, sys
def letras(i):
    s = ""; i += 1
    while i:
        i, r = divmod(i - 1, 26); s = chr(65 + r) + s
    return s

def escribir(EJ, banco, prefijo, titulo, niveles, nota="", nombre_script="gen_directos.py"):
    raiz = f"{RAIZ}/bancos/{banco}"
    os.makedirs(raiz, exist_ok=True)
    with open(f"{raiz}/ejercicios.tex", "w") as f:
        f.write("%!TEX encoding = UTF-8\n% Generado por verificacion/U3/" + nombre_script
                + "; las cifras de las soluciones se calcularon en Python.\n")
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
        if nota: f.write(f"% {nota}\n")
        f.write("\\ExcluidosBanco{}\n")

if __name__ == "__main__":
    escribir(EJ, "U3-sistemas-directos", "linDir", "Sistemas de ecuaciones lineales: métodos directos",
             {"basico": [1, 2, 3, 4, 5, 6], "intermedio": list(range(7, 17)), "avanzado": list(range(17, 23)),
              "codigo": list(range(23, 28)), "aplicacion": list(range(28, 34))})
    print(len(EJ), "ejercicios")
