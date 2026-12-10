"""Genera bancos/U3-sistemas-iterativos; ejecuta los programas de codigo/
y guarda sus salidas en codigo/*-salida.txt. Requiere gen_directos.py."""
import numpy as np, itertools
from lib import *
import gen_directos as GD          # reutiliza ej(), sis(), comprobar(), escribir()

EJ = []
def ej(com, enun, fuente, sol):
    EJ.append((com, enun.strip(), fuente, sol.strip()))
CH, BU, sis, comprobar, RAIZ = GD.CH, GD.BU, GD.sis, GD.comprobar, GD.RAIZ
BANCO = "U3-sistemas-iterativos"
def codigo(f):
    return r"\VerbatimInput[fontsize=\small,frame=single]{\RaizBanco bancos/" + BANCO + "/codigo/" + f + "}"

def despejes(A, b, metodo="j", w=1.0):
    """Fórmulas de actualización en LaTeX."""
    A = np.array(A, float); n = len(b); filas = []
    for i in range(n):
        t = num(b[i])
        for j in range(n):
            if j == i or A[i, j] == 0: continue
            sup = "(k)" if (metodo == "j" or j > i) else "(k+1)"
            c = -A[i, j]
            t += ("+" if c > 0 else "-") + ("" if abs(abs(c) - 1) < 1e-12 else num(abs(c))) + f"x_{{{j+1}}}^{{{sup}}}"
        fr = r"\dfrac{" + t + "}{" + num(A[i, i]) + "}"
        if w != 1.0:
            fr = f"{num(1-w)}x_{{{i+1}}}^{{(k)}}+{num(w)}\\," + fr
        filas.append(f"x_{{{i+1}}}^{{(k+1)}}&={fr}")
    return r"\begin{aligned}" + r"\\[2pt] ".join(filas) + r"\end{aligned}"

def dominancia(A):
    A = np.abs(np.array(A, float)); out = []
    for i in range(len(A)):
        s = A[i].sum() - A[i, i]
        out.append(f"$|{num(A[i,i])}|{'>' if A[i,i] > s else ('=' if A[i,i] == s else '<')}{num(s)}$")
    return ", ".join(out)

# ------------------------------------------------------------------ BÁSICO
A1a = np.array([[3, -1, 1], [3, 6, 2], [3, 3, 7.]]); b1a = np.array([1, 0, 4.])
A1b = np.array([[10, -1, 0], [-1, 10, -2], [0, -2, 10.]]); b1b = np.array([9, 7, 6.])

# 1. Burden 7.3 1a Jacobi
x, f = iterar(A1a, b1a, "j", imax=2)
ej("Burden 7.3 1a",
r"""
Calcule las dos primeras iteraciones del método de Jacobi para
\[
""" + sis(A1a, b1a) + r"""
\]
partiendo de $x^{(0)}=(0,0,0)^T$. ¿Se puede garantizar la convergencia?
""", BU + "ejercicio 1a del conjunto 7.3, p. 459.",
r"""
Se despeja la incógnita de la diagonal en cada ecuación; en Jacobi todo el lado derecho usa la iteración anterior:
\[
""" + despejes(A1a, b1a, "j") + r"""
\]
""" + tabla_iter(f, 3, "dif", d=4) + r"""
Por ejemplo, $x_1^{(2)}=(1+x_2^{(1)}-x_3^{(1)})/3=(1+0-0.5714)/3=""" + num(f[1][1][0]) + r"""$.

Convergencia: la matriz es diagonalmente dominante por filas (""" + dominancia(A1a) + r"""), así que Jacobi converge para cualquier $x^{(0)}$.
""")

# 2. Burden 7.3 3a Gauss-Seidel
x, f = iterar(A1a, b1a, "gs", imax=2)
ej("Burden 7.3 3a",
r"""
Calcule las dos primeras iteraciones del método de Gauss-Seidel para
\[
""" + sis(A1a, b1a) + r"""
\]
partiendo de $x^{(0)}=(0,0,0)^T$. ¿En qué se diferencia de Jacobi?
""", BU + "ejercicio 3a del conjunto 7.3, p. 460.",
r"""
En Gauss-Seidel cada valor nuevo se usa apenas se calcula:
\[
""" + despejes(A1a, b1a, "gs") + r"""
\]
""" + tabla_iter(f, 3, "dif", d=4) + r"""
Primera iteración: $x_1=1/3=0.3333$; $x_2=(0-3(0.3333))/6=-0.1667$; $x_3=(4-3(0.3333)-3(-0.1667))/7=0.5$.

Diferencia con Jacobi: Jacobi usa solo los valores de la iteración anterior (se puede calcular en paralelo); Gauss-Seidel usa los más recientes y suele converger más rápido. La solución exacta es $""" + vec(np.linalg.solve(A1a, b1a)).replace("bmatrix", "pmatrix") + r"""$.
""")

# 3. Burden 7.3 1b/3b Jacobi y GS
xj, fj = iterar(A1b, b1b, "j", imax=2); xg, fg = iterar(A1b, b1b, "gs", imax=2)
ej("Burden 7.3 1b y 3b",
r"""
Para el sistema
\[
""" + sis(A1b, b1b) + r"""
\]
calcule dos iteraciones de Jacobi y dos de Gauss-Seidel desde $x^{(0)}=0$. ¿Cuál se acerca más a la solución $(0.9958,\ 0.9579,\ 0.7916)$?
""", BU + "ejercicios 1b (p. 459) y 3b (p. 460) del conjunto 7.3.",
r"""
Jacobi:
""" + tabla_iter(fj, 3, "dif", d=4) + r"""
Gauss-Seidel:
""" + tabla_iter(fg, 3, "dif", d=4) + r"""
Con la solución $x=""" + "(" + ", ".join(num(v) for v in np.linalg.solve(A1b, b1b)) + ")" + r"""$, el error después de dos iteraciones es $""" + num(np.max(abs(fj[1][1] - np.linalg.solve(A1b, b1b)))) + r"""$ con Jacobi y $""" + num(np.max(abs(fg[1][1] - np.linalg.solve(A1b, b1b)))) + r"""$ con Gauss-Seidel: Gauss-Seidel está más cerca.
""")

# 4. Chapra 11.11 GS en el sistema 9.8
A98, b98 = GD.A98, GD.b98
x, f = iterar(A98, b98, "gs", es=5)
ej("Chapra 11.11",
r"""
Use el método de Gauss-Seidel para resolver
\[
""" + sis(A98, b98) + r"""
\]
hasta que el error relativo porcentual aproximado de todas las incógnitas sea menor que $\varepsilon_s=5\%$. Parta de $x=(0,0,0)$.
""", CH + "problema 11.11, p. 251.",
r"""
La matriz es diagonalmente dominante (""" + dominancia(A98) + r"""), así que el método converge.
\[
""" + despejes(A98, b98, "gs") + r"""
\]
""" + tabla_iter(f, 3, "ea", d=4) + r"""
Se detiene en la iteración """ + str(f[-1][0]) + r""" porque $\varepsilon_a=""" + sig(f[-1][2], 3) + r"""\%<5\%$. La solución exacta es $(0.5,\ 8,\ -6)$. """ + comprobar(A98, np.linalg.solve(A98, b98), b98).replace("Comprobación", "Comprobación de la exacta"))

# 5. Burden 7.4 1b SOR
x, f = iterar(A1b, b1b, "gs", w=1.1, imax=2)
ej("Burden 7.4 1b",
r"""
Calcule las dos primeras iteraciones del método SOR con $\omega=1.1$, desde $x^{(0)}=0$, para
\[
""" + sis(A1b, b1b) + r"""
\]
""", BU + "ejercicio 1b del conjunto 7.4, p. 467.",
r"""
SOR combina el valor de Gauss-Seidel con el anterior: $x_i^{(k+1)}=(1-\omega)x_i^{(k)}+\omega\,x_{i,\text{GS}}$.
\[
""" + despejes(A1b, b1b, "gs", w=1.1) + r"""
\]
""" + tabla_iter(f, 3, "dif", d=4) + r"""
Primera iteración: $x_1=1.1(9/10)=0.99$; $x_2=1.1(7+0.99)/10=""" + num(f[0][1][1]) + r"""$; $x_3=1.1(6+2(""" + num(f[0][1][1]) + r"""))/10=""" + num(f[0][1][2]) + r"""$.
""")

# ------------------------------------------------------------------ INTERMEDIO
Ar = np.array([[15, -3, -1], [-3, 18, -6], [-4, -1, 12.]]); br = np.array([3800, 1200, 2350.])
xr = np.linalg.solve(Ar, br)
# 6. Chapra 11.9
x, f = iterar(Ar, br, "gs", es=5)
ej("Chapra 11.9",
r"""
Las concentraciones $c_i$ (g/m$^3$) de tres reactores acoplados cumplen
\[
15c_1-3c_2-c_3=3800,\qquad -3c_1+18c_2-6c_3=1200,\qquad -4c_1-c_2+12c_3=2350.
\]
Resuelva con el método de Gauss-Seidel hasta $\varepsilon_s=5\%$, partiendo de $c=(0,0,0)$. Justifique la convergencia.
""", CH + "problema 11.9, p. 251.",
r"""
Dominancia diagonal: """ + dominancia(Ar) + r""", así que converge.
\[
""" + despejes(Ar, br, "gs").replace("x_", "c_") + r"""
\]
""" + tabla_iter(f, 3, "ea", d=2).replace("$x_", "$c_") + r"""
Se detiene en $k=""" + str(f[-1][0]) + r"""$ con $\varepsilon_a=""" + sig(f[-1][2], 3) + r"""\%$. La solución exacta es $c=(""" + ", ".join(num(v, 2) for v in xr) + r""")$ g/m$^3$.
""")

# 7. Chapra 11.10
x, f = iterar(Ar, br, "j", es=5)
ej("Chapra 11.10",
r"""
Resuelva el sistema de los reactores
\[
15c_1-3c_2-c_3=3800,\qquad -3c_1+18c_2-6c_3=1200,\qquad -4c_1-c_2+12c_3=2350
\]
con el método de Jacobi hasta $\varepsilon_s=5\%$, desde $c=(0,0,0)$. Compare con el resultado de Gauss-Seidel (4 iteraciones, $c\approx(319.33,\ 226.54,\ 321.15)$).
""", CH + "problema 11.10, p. 251.",
r"""
\[
""" + despejes(Ar, br, "j").replace("x_", "c_") + r"""
\]
""" + tabla_iter(f, 3, "ea", d=2).replace("$x_", "$c_") + r"""
Con $\varepsilon_s=5\%$ ambos métodos se detienen en la iteración 4, pero Gauss-Seidel llega más cerca: su $\varepsilon_a$ final es $1.43\%$ frente a $4.79\%$ y su error máximo es $""" + num(np.max(abs(iterar(Ar, br, "gs", es=5)[0] - xr)), 2) + r"""$ frente a $""" + num(np.max(abs(x - xr)), 2) + r"""$ g/m$^3$, porque Jacobi no aprovecha los valores recién calculados. Solución exacta: $c=(""" + ", ".join(num(v, 2) for v in xr) + r""")$.
""")

# 8. Chapra 11.12 reordenar + relajación 0.95
A0 = np.array([[-3, 1, 12], [6, -1, -1], [6, 9, 1.]]); b0 = np.array([50, 3, 40.])
P = [1, 2, 0]; A = A0[P]; b = b0[P]
xa, fa = iterar(A, b, "gs", es=5); xb, fb = iterar(A, b, "gs", w=0.95, es=5)
ej("Chapra 11.12",
r"""
Resuelva con Gauss-Seidel a) sin relajación y b) con relajación $\lambda=0.95$, hasta $\varepsilon_s=5\%$:
\[
""" + sis(A0, b0) + r"""
\]
Si es necesario, reordene las ecuaciones para lograr la convergencia.
""", CH + "problema 11.12, p. 251.",
r"""
Tal como está, la diagonal es $(-3,-1,1)$ y no es dominante. Se reordena: la ecuación con $6x_1$ primero, la de $9x_2$ segunda y la de $12x_3$ tercera:
\[
""" + sis(A, b) + r"""
\]
Ahora sí es dominante (""" + dominancia(A) + r""").

a) Sin relajación:
""" + tabla_iter(fa, 3, "ea") + r"""
b) Con $\lambda=0.95$, $x_i^{\text{nuevo}}=0.95\,x_i^{\text{GS}}+0.05\,x_i^{\text{anterior}}$:
""" + tabla_iter(fb, 3, "ea") + r"""
Solución exacta: $x=(""" + ", ".join(num(v) for v in np.linalg.solve(A, b)) + r""")$. La subrelajación ($\lambda<1$) no acelera aquí: sirve para amortiguar oscilaciones, y este sistema no las tiene.
""")

# 9. Chapra 11.13 (sistema 9.11) reordenar + 1.2
A0 = GD.A911; b0 = GD.b911
P = [2, 0, 1]; A = A0[P]; b = b0[P]
xa, fa = iterar(A, b, "gs", es=5); xb, fb = iterar(A, b, "gs", w=1.2, es=5)
ej("Chapra 11.13",
r"""
Resuelva con Gauss-Seidel a) sin relajación y b) con relajación $\lambda=1.2$, hasta $\varepsilon_s=5\%$:
\[
""" + sis(A0, b0) + r"""
\]
Si es necesario, reordene las ecuaciones para lograr la convergencia.
""", CH + "problema 11.13, p. 251.",
r"""
Se reordena para dejar los coeficientes grandes en la diagonal ($-8x_1$, $-6x_2$, $7x_3$):
\[
""" + sis(A, b) + r"""
\]
Dominancia: """ + dominancia(A) + r""".

a) Sin relajación:
""" + tabla_iter(fa, 3, "ea") + r"""
b) Con $\lambda=1.2$:
""" + tabla_iter(fb, 3, "ea") + r"""
Solución exacta: $x=(""" + ", ".join(num(v) for v in np.linalg.solve(A, b)) + r""")$. Con este criterio, la sobrerrelajación necesita """ + ("las mismas" if len(fa) == len(fb) else ("más" if len(fb) > len(fa) else "menos")) + r""" iteraciones (""" + str(len(fb)) + " frente a " + str(len(fa)) + r"""): $\lambda=1.2$ no es el valor óptimo para este sistema.
""")

# 10. Burden 7.3 11
A = np.array([[1, 0, -1], [-0.5, 1, -0.25], [1, -0.5, 1]]); b = np.array([0.2, -1.425, 2])
rg = radio_espectral(A, "gs")[0]
x, f = iterar(A, b, "gs", tol=1e-2, imax=300)
A2 = A.copy(); A2[0, 2] = -2; rg2 = radio_espectral(A2, "gs")[0]; x2, f2 = iterar(A2, b, "gs", tol=1e-2, imax=300)
ej("Burden 7.3 11",
r"""
El sistema
\[
x_1-x_3=0.2,\qquad -\tfrac12x_1+x_2-\tfrac14x_3=-1.425,\qquad x_1-\tfrac12x_2+x_3=2
\]
tiene solución $(0.9,\,-0.8,\,0.7)^T$.
\begin{enumerate}[a)]
\item ¿La matriz es estrictamente diagonal dominante?
\item Calcule el radio espectral de la matriz de iteración de Gauss-Seidel, $T_g=(D-L)^{-1}U$.
\item Aplique Gauss-Seidel desde $x^{(0)}=0$ con tolerancia $10^{-2}$ en la norma infinito (máximo 300 iteraciones).
\item ¿Qué ocurre en c) si la primera ecuación se cambia por $x_1-2x_3=0.2$?
\end{enumerate}
""", BU + "ejercicio 11 del conjunto 7.3, p. 460.",
r"""
a) No: """ + dominancia(A) + r""". En la fila 1 y en la fila 3 la diagonal no supera la suma del resto.

b) $\rho(T_g)=""" + num(rg) + r"""<1$, así que Gauss-Seidel converge aunque la matriz no sea dominante (la dominancia es suficiente, no necesaria).

c) """ + tabla_iter(f, 3, "dif", max_filas=8) + r"""
Se detiene en $k=""" + str(f[-1][0]) + r"""$ con $x\approx(""" + ", ".join(num(v) for v in x) + r""")$. La convergencia es lenta porque $\rho(T_g)$ está cerca de 1.

d) Con $-2x_3$: $\rho(T_g)=""" + num(rg2) + r"""""" + (">1" if rg2 > 1 else "<1") + r"""$; las iteraciones """ + ("divergen" if rg2 > 1 else "convergen") + r""" (después de """ + str(len(f2)) + r""" iteraciones, $\|x^{(k)}\|_\infty\approx""" + sig(np.max(abs(x2)), 3) + r"""$).
""")

# ------------------------------------------------------------------ AVANZADO
# 11. Burden 7.3 9
A = np.array([[2, -1, 1], [2, 2, 2], [-1, -1, 2.]]); b = np.array([-1, 4, -5.])
rj = radio_espectral(A, "j")[0]; rg = radio_espectral(A, "gs")[0]
xj, fj = iterar(A, b, "j", imax=25); xg, fg = iterar(A, b, "gs", tol=1e-5, imax=200)
ej("Burden 7.3 9",
r"""
El sistema
\[
""" + sis(A, b) + r"""
\]
tiene solución $(1,2,-1)^T$.
\begin{enumerate}[a)]
\item Muestre que el radio espectral de la matriz de Jacobi es $\rho(T_j)=\sqrt5/2>1$.
\item Muestre que Jacobi desde $x^{(0)}=0$ no da una buena aproximación después de 25 iteraciones.
\item Muestre que $\rho(T_g)=1/2$.
\item Use Gauss-Seidel desde $x^{(0)}=0$ con tolerancia $10^{-5}$ en la norma infinito.
\end{enumerate}
""", BU + "ejercicio 9 del conjunto 7.3, p. 460.",
r"""
a) $T_j=D^{-1}(L+U)=\begin{bmatrix}0&0.5&-0.5\\-1&0&-1\\0.5&0.5&0\end{bmatrix}$. Su polinomio característico es $\det(\lambda I-T_j)=\lambda^3+\tfrac54\lambda=\lambda(\lambda^2+\tfrac54)$, con raíces $0$ y $\pm i\sqrt5/2$. Así $\rho(T_j)=\sqrt5/2\approx""" + num(rj) + r""">1$.

b) Después de 25 iteraciones $x^{(25)}\approx(""" + ", ".join(sig(v, 4) for v in xj) + r""")$: muy lejos de $(1,2,-1)$; el error crece como $(\sqrt5/2)^k$.

c) $T_g=(D-L)^{-1}U=\begin{bmatrix}0&0.5&-0.5\\0&-0.5&-0.5\\0&0&-0.5\end{bmatrix}$, triangular superior: sus valores propios son $0,-\tfrac12,-\tfrac12$, de modo que $\rho(T_g)=""" + num(rg) + r"""$.

d) Gauss-Seidel converge en """ + str(len(fg)) + r""" iteraciones a $x\approx(""" + ", ".join(num(v, 5) for v in xg) + r""")$. Cada iteración reduce el error a la mitad, aproximadamente.

Conclusión: para un mismo sistema, uno de los métodos puede diverger y el otro converger; lo decide $\rho(T)$.
""")

# 12. Burden 7.3 10
A = np.array([[1, 2, -2], [1, 1, 1], [2, 2, 1.]]); b = np.array([7, 2, 5.])
rj = radio_espectral(A, "j")[0]; rg = radio_espectral(A, "gs")[0]
xj, fj = iterar(A, b, "j", tol=1e-5, imax=50); xg, fg = iterar(A, b, "gs", imax=25)
ej("Burden 7.3 10",
r"""
El sistema
\[
""" + sis(A, b) + r"""
\]
tiene solución $(1,2,-1)^T$.
\begin{enumerate}[a)]
\item Muestre que $\rho(T_j)=0$.
\item Use Jacobi desde $x^{(0)}=0$ con tolerancia $10^{-5}$ en la norma infinito.
\item Muestre que $\rho(T_g)=2$.
\item Muestre que Gauss-Seidel desde $x^{(0)}=0$ no da una buena aproximación en 25 iteraciones.
\end{enumerate}
""", BU + "ejercicio 10 del conjunto 7.3, p. 460.",
r"""
a) $T_j=\begin{bmatrix}0&-2&2\\-1&0&-1\\-2&-2&0\end{bmatrix}$ y $\det(\lambda I-T_j)=\lambda^3$, así que todos sus valores propios son 0 y $\rho(T_j)=0$. Como $T_j^3=0$, Jacobi llega a la solución exacta en 3 iteraciones.

b) """ + tabla_iter(fj, 3, "dif") + r"""
La iteración 4 solo confirma que la diferencia es 0.

c) $T_g=\begin{bmatrix}0&-2&2\\0&2&-3\\0&0&2\end{bmatrix}$ es triangular superior con valores propios $0,2,2$: $\rho(T_g)=""" + num(rg) + r"""$.

d) Después de 25 iteraciones $x^{(25)}\approx(""" + ", ".join(sig(v, 4) for v in xg) + r""")$: las iteraciones divergen.

Este ejemplo muestra que Gauss-Seidel no siempre es mejor que Jacobi.
""")

# 13. Chapra 11.15 tres conjuntos
S1 = np.array([[8, 3, 1], [-6, 0, 7], [2, 4, -1.]]); c1 = np.array([12, 1, 5.])
S2 = np.array([[1, 1, 5], [1, 4, -1], [3, 1, -1.]]); c2 = np.array([7, 4, 4.])
S3 = np.array([[-1, 3, 5], [-2, 4, -5], [0, 2, -1.]]); c3 = np.array([7, -3, 1.])
R1 = S1[[0, 2, 1]]; d1 = c1[[0, 2, 1]]; R2 = S2[[2, 1, 0]]; d2 = c2[[2, 1, 0]]
x1, f1 = iterar(R1, d1, "gs", es=0.5); x2, f2 = iterar(R2, d2, "gs", es=0.5)
radios = []
for p in itertools.permutations(range(3)):
    M = S3[list(p)]
    if np.all(np.diag(M) != 0):
        radios.append((p, radio_espectral(M, "gs")[0]))
x3, f3 = iterar(S3, c3, "gs", imax=5)
def lin(M, c, v="xyz"):
    return GD.sis(M, c).replace("x_{1}", v[0]).replace("x_{2}", v[1]).replace("x_{3}", v[2])
ej("Chapra 11.15",
r"""
De los tres sistemas siguientes, identifique cuál o cuáles \emph{no} se pueden resolver con Gauss-Seidel. Muestre que la iteración no converge y explique con qué criterio lo decide.
\[
\text{(1)}\ \ """ + lin(S1, c1) + r"""\qquad
\text{(2)}\ \ """ + lin(S2, c2) + r"""\qquad
\text{(3)}\ \ """ + lin(S3, c3) + r"""
\]
Para los que sí se puedan, reordene las ecuaciones y resuélvalos.
""", CH + "problema 11.15, p. 251.",
r"""
Criterio: se reordenan las ecuaciones buscando dominancia diagonal; si no se consigue, se calcula $\rho(T_g)$ o se observa si $\varepsilon_a$ deja de disminuir.

Sistema (1): con el orden 1, 3, 2 la diagonal es $(8,4,7)$ y es dominante (""" + dominancia(R1) + r"""). Gauss-Seidel converge a $(""" + ", ".join(num(v, 3) for v in x1) + r""")$ en """ + str(len(f1)) + r""" iteraciones ($\varepsilon_s=0.5\%$); la solución exacta es $(1,1,1)$.

Sistema (2): con el orden 3, 2, 1 la diagonal es $(3,4,5)$ y es dominante (""" + dominancia(R2) + r"""). Converge a $(""" + ", ".join(num(v, 3) for v in x2) + r""")$ en """ + str(len(f2)) + r""" iteraciones; la exacta es $(1.35,\ 0.9,\ 0.95)$.

Sistema (3): $x$ solo aparece con coeficientes $-1$ y $-2$ en ecuaciones donde $y$ o $z$ pesan más, así que ningún orden es dominante. Con los órdenes que no dejan ceros en la diagonal, $\rho(T_g)$ vale """ + ", ".join(num(r, 3) for _, r in radios) + r""": nunca es menor que 1. Con el orden original:
""" + tabla_iter(f3, 3, "ea", d=2) + r"""
$\varepsilon_a$ no disminuye y los valores crecen: no converge. La solución $(1,1,1)$ existe ($\det=-32$), pero hay que hallarla con un método directo.
""")

# 14. Burden 7.4 7 omega óptimo
rj = radio_espectral(A1b, "j")[0]; wopt = 2 / (1 + np.sqrt(1 - rj**2))
x, f = iterar(A1b, b1b, "gs", w=wopt, tol=1e-3)
ej("Burden 7.4 7",
r"""
La matriz del sistema
\[
""" + sis(A1b, b1b) + r"""
\]
es tridiagonal y definida positiva, así que el factor de relajación óptimo es
\[
\omega_{\text{ópt}}=\frac{2}{1+\sqrt{1-\rho(T_j)^2}}.
\]
\begin{enumerate}[a)]
\item Verifique que la matriz es definida positiva y calcule $\rho(T_j)$.
\item Calcule $\omega_{\text{ópt}}$ y resuelva con SOR con ese valor desde $x^{(0)}=0$ y tolerancia $10^{-3}$ en la norma infinito.
\end{enumerate}
""", BU + "ejercicio 7 del conjunto 7.4, p. 468; teorema 7.26, p. 467.",
r"""
a) Es simétrica y sus menores principales son $10>0$, $99>0$ y $\det A=""" + num(np.linalg.det(A1b)) + r""">0$: es definida positiva.

$T_j=\begin{bmatrix}0&0.1&0\\0.1&0&0.2\\0&0.2&0\end{bmatrix}$, \ $\det(\lambda I-T_j)=\lambda^3-0.05\lambda$, así que $\rho(T_j)=\sqrt{0.05}=""" + num(rj, 6) + r"""$.

b) $\omega_{\text{ópt}}=\dfrac{2}{1+\sqrt{1-0.05}}=""" + num(wopt, 6) + r"""$, apenas mayor que 1: como $\rho(T_j)$ es pequeño, Gauss-Seidel ya converge rápido y la relajación casi no ayuda.
""" + tabla_iter(f, 3, "dif") + r"""
""")

# ------------------------------------------------------------------ CÓDIGO
import subprocess, os
def salida(f):
    d = f"{RAIZ}/bancos/{BANCO}/codigo"
    out = subprocess.run(["python3", f + ".py"], cwd=d, capture_output=True, text=True, check=True).stdout
    open(f"{d}/{f}-salida.txt", "w").write(out)
    return f
def verb(f):
    return (r"\VerbatimInput[fontsize=\small]{\RaizBanco bancos/" + BANCO + "/codigo/" + f + "-salida.txt}")

# 15. Chapra 11.26
ej("Chapra 11.26",
r"""
Escriba en Python una función \texttt{gauss\_seidel(A, b, x0, es, lam, imax)} con relajación $\lambda$ y criterio de parada $\varepsilon_a<\varepsilon_s$ (error relativo porcentual máximo). Pruébela con
\[
3x_1-0.1x_2-0.2x_3=7.85,\qquad 0.1x_1+7x_2-0.3x_3=-19.3,\qquad 0.3x_1-0.2x_2+10x_3=71.4,
\]
cuya solución exacta es $(3,\,-2.5,\,7)$, con $\varepsilon_s=10^{-5}\%$ y $\lambda=1$.
""", CH + "problema 11.26, p. 252; datos del ejemplo 11.3, p. 241.",
codigo("U3-gauss-seidel.py") + "\nSalida:\n" + verb(salida("U3-gauss-seidel")) + r"""
La primera iteración coincide con el ejemplo 11.3 ($x_1=2.616667$, $x_2=-2.794524$, $x_3=7.005610$). La convergencia es rápida porque la matriz es fuertemente diagonal dominante.
""")

# 16. Jacobi con tolerancia (Burden 7.3 5b)
ej("Burden 7.3 5b",
r"""
Escriba en Python una función \texttt{jacobi(A, b, x0, tol, nmax)} que detenga las iteraciones cuando $\|x^{(k)}-x^{(k-1)}\|_\infty<\text{tol}$ y que avise si hay ceros en la diagonal. Úsela para resolver
\[
10x_1-x_2=9,\qquad -x_1+10x_2-2x_3=7,\qquad -2x_2+10x_3=6
\]
con $\text{tol}=10^{-3}$ desde $x^{(0)}=0$.
""", BU + "ejercicio 5b del conjunto 7.3, p. 460; algoritmo 7.1.",
codigo("U3-jacobi.py") + "\nSalida:\n" + verb(salida("U3-jacobi")) + r"""
Se usa la forma vectorial $x^{(k)}=D^{-1}\big(b-(A-D)x^{(k-1)}\big)$, que es exactamente Jacobi porque todo el lado derecho usa la iteración anterior. La solución exacta es
\[x=(0.995789,\ 0.957895,\ 0.791579).\]
""")

# 17. SOR barrido de omega (Burden 7.4 5b)
ej("Burden 7.4 5b",
r"""
Escriba en Python una función \texttt{sor(A, b, w, tol)} y úsela para resolver
\[
10x_1-x_2=9,\qquad -x_1+10x_2-2x_3=7,\qquad -2x_2+10x_3=6
\]
con $\text{tol}=10^{-6}$ en la norma infinito, para $\omega=0.8,0.9,\dots,1.8$ y para $\omega_{\text{ópt}}=2/(1+\sqrt{1-\rho(T_j)^2})$. Haga una tabla de iteraciones contra $\omega$ y comente.
""", BU + "ejercicio 5b del conjunto 7.4, p. 468 (adaptado: barrido de $\\omega$); teorema 7.26, p. 467.",
codigo("U3-sor-omega.py") + "\nSalida:\n" + verb(salida("U3-sor-omega")) + r"""
El mínimo de iteraciones está en $\omega_{\text{ópt}}\approx1.0128$. Para $\omega<1$ (subrelajación) y para $\omega$ grandes el número de iteraciones crece; con $\omega\ge2$ SOR diverge. Aquí la ganancia frente a Gauss-Seidel ($\omega=1$) es pequeña porque $\rho(T_j)=0.22$ ya es pequeño.
""")

# 18. Burden 7.3 15 sistema de 80
ej("Burden 7.3 15",
r"""
Sea $A$ la matriz de $80\times80$ con
\[
a_{ij}=\begin{cases}2i, & j=i,\\ 0.5i, & |j-i|=2,\\ 0.25i, & |j-i|=4,\\ 0, & \text{en otro caso,}\end{cases}
\qquad b_i=\pi.
\]
Construya $A$ en Python, verifique si es diagonalmente dominante y resuelva $Ax=b$ con a) Jacobi y b) Gauss-Seidel, con tolerancia $10^{-5}$ en la norma infinito desde $x^{(0)}=0$. Compare el número de iteraciones y el error frente a \texttt{numpy.linalg.solve}.
""", BU + "ejercicio 15 del conjunto 7.3, p. 461.",
codigo("U3-sistema-80.py") + "\nSalida:\n" + verb(salida("U3-sistema-80")) + r"""
La fila $i$ tiene diagonal $2i$ y fuera de ella a lo sumo $2(0.5i)+2(0.25i)=1.5i<2i$: es diagonalmente dominante y ambos métodos convergen. Gauss-Seidel necesita unas cuatro veces menos iteraciones. Observe que el error real queda por debajo de $10^{-5}$ en ambos casos, pero la tolerancia limita la diferencia entre iteraciones, no el error.
""")

# ------------------------------------------------------------------ APLICACIÓN
# 19. Chapra 12.29 circuito con GS
A = np.array([[55, 0, -25], [0, -37, -4], [-25, -4, 29.]]); b = np.array([-200, -250, 100.])
x, f = iterar(A, b, "gs", es=1)
ej("Chapra 12.29",
r"""
Al aplicar la ley de mallas a un circuito se obtuvo
\[
55I_1-25I_4=-200,\qquad -37I_3-4I_4=-250,\qquad -25I_1-4I_3+29I_4=100
\]
(corrientes en A). Resuelva con Gauss-Seidel hasta $\varepsilon_s=1\%$ desde corrientes nulas. ¿Por qué se puede garantizar la convergencia?
""", CH + "problema 12.29, p. 266.",
r"""
Las incógnitas son $I_1,I_3,I_4$. Dominancia: """ + dominancia(A) + r""". Las filas 1 y 2 son estrictamente dominantes y la 3 solo débilmente ($29=25+4$), así que el criterio de dominancia estricta no basta. Pero el radio espectral de la matriz de Gauss-Seidel es $\rho(T_g)=""" + num(radio_espectral(A, "gs")[0]) + r"""<1$, así que Gauss-Seidel converge.
\[
""" + despejes(A, b, "gs").replace("x_{1}", "I_{1}").replace("x_{2}", "I_{3}").replace("x_{3}", "I_{4}") + r"""
\]
""" + tabla_iter(f, 3, "ea").replace("$x_{1}$", "$I_1$").replace("$x_{2}$", "$I_3$").replace("$x_{3}$", "$I_4$") + r"""
Solución exacta: $I_1=""" + num(np.linalg.solve(A, b)[0]) + r"""$, $I_3=""" + num(np.linalg.solve(A, b)[1]) + r"""$, $I_4=""" + num(np.linalg.solve(A, b)[2]) + r"""$ A. El signo negativo de $I_1$ indica que circula en sentido contrario al supuesto.
""")

# 20. Chapra 12.39 placa
A = np.array([[4, -1, -1, 0], [-1, 4, 0, -1], [-1, 0, 4, -1], [0, -1, -1, 4.]])
b = np.array([275, 75, 225, 25.])     # orden T11, T21, T12, T22
x, f = iterar(A, b, "gs", es=1)
ej("Chapra 12.39",
r"""
La temperatura de estado estable en una placa cuadrada cumple la ecuación de Laplace. Con una malla de $2\times2$ nodos interiores ($T_{11},T_{21}$ abajo y $T_{12},T_{22}$ arriba) y bordes a $200\,^\circ$C (izquierdo), $0\,^\circ$C (derecho), $75\,^\circ$C (inferior) y $25\,^\circ$C (superior), la aproximación por diferencias finitas dice que cada nodo interior es el promedio de sus cuatro vecinos:
\[
T_{ij}=\frac{T_{i+1,j}+T_{i-1,j}+T_{i,j+1}+T_{i,j-1}}{4}.
\]
Plantee las cuatro ecuaciones y resuélvalas con Gauss-Seidel hasta $\varepsilon_s=1\%$, partiendo de temperaturas nulas.
""", CH + "problema 12.39, p. 268.",
r"""
Cada nodo interior toca dos bordes y dos nodos interiores:
\[
\begin{aligned}
4T_{11}-T_{21}-T_{12}&=200+75=275, & 4T_{21}-T_{11}-T_{22}&=0+75=75,\\
4T_{12}-T_{11}-T_{22}&=200+25=225, & 4T_{22}-T_{21}-T_{12}&=0+25=25.
\end{aligned}
\]
La matriz es diagonalmente dominante ($4>2$), así que Gauss-Seidel converge. Con el orden $T_{11},T_{21},T_{12},T_{22}$:
""" + tabla_iter(f, 4, "ea", d=2).replace("$x_{1}$", "$T_{11}$").replace("$x_{2}$", "$T_{21}$").replace("$x_{3}$", "$T_{12}$").replace("$x_{4}$", "$T_{22}$") + r"""
Solución exacta: $T_{11}=""" + num(np.linalg.solve(A, b)[0], 3) + r"""$, $T_{21}=""" + num(np.linalg.solve(A, b)[1], 3) + r"""$, $T_{12}=""" + num(np.linalg.solve(A, b)[2], 3) + r"""$, $T_{22}=""" + num(np.linalg.solve(A, b)[3], 3) + r"""$ $^\circ$C. Los nodos cercanos al borde caliente son los más calientes, como se espera.
""")

# 21. Burden 7.3 16 caminata aleatoria
ej("Burden 7.3 16",
r"""
Un objeto puede estar en uno de los $n+1$ puntos $x_0,\dots,x_n$. Desde $x_i$ pasa a $x_{i-1}$ o a $x_{i+1}$ con probabilidad $\tfrac12$ cada una. La probabilidad $P_i$ de llegar a $x_0$ antes que a $x_n$ cumple
\[
P_i=\tfrac12P_{i-1}+\tfrac12P_{i+1},\qquad i=1,\dots,n-1,\qquad P_0=1,\ P_n=0.
\]
\begin{enumerate}[a)]
\item Escriba el sistema lineal para $P_1,\dots,P_{n-1}$ y su matriz.
\item Resuélvalo con Gauss-Seidel en Python para $n=10$ y $n=50$ (tolerancia $10^{-8}$).
\item Repita con probabilidad $\alpha=\tfrac13$ de moverse a la izquierda y $1-\alpha$ a la derecha: $P_i=\alpha P_{i-1}+(1-\alpha)P_{i+1}$.
\end{enumerate}
""", BU + "ejercicio 16 del conjunto 7.3, p. 461 (se usan $n=10$ y $50$).",
r"""
a) $P_i-\tfrac12P_{i-1}-\tfrac12P_{i+1}=0$; en la primera ecuación $P_0=1$ pasa al lado derecho:
\[
\begin{bmatrix}1&-\tfrac12&&\\-\tfrac12&1&-\tfrac12&\\&\ddots&\ddots&\ddots\\&&-\tfrac12&1\end{bmatrix}
\begin{bmatrix}P_1\\P_2\\\vdots\\P_{n-1}\end{bmatrix}=\begin{bmatrix}\tfrac12\\0\\\vdots\\0\end{bmatrix}.
\]
La matriz es tridiagonal, simétrica y definida positiva, pero solo débilmente dominante ($1=\tfrac12+\tfrac12$ en las filas internas).

b) y c)
""" + codigo("U3-caminata.py") + "\nSalida:\n" + verb(salida("U3-caminata")) + r"""
Para $\alpha=\tfrac12$ la solución exacta es $P_i=1-i/n$ (con $n=10$: $P_1=0.9$, $P_5=0.5$). Para $\alpha=\tfrac13$, $P_i=\dfrac{\rho^i-\rho^n}{1-\rho^n}$ con $\rho=\alpha/(1-\alpha)=\tfrac12$, así que $P_1\approx0.5$.

Con $\alpha=\tfrac12$ y $n=50$ Gauss-Seidel necesita más de 3000 iteraciones y el error ($\approx2.5\times10^{-6}$) es mucho mayor que la tolerancia: cuando $\rho(T_g)$ está muy cerca de 1, una diferencia pequeña entre iteraciones no garantiza un error pequeño. Para este sistema tridiagonal es mejor el algoritmo de Thomas.
""")

# 22. Chapra 12.30 con Jacobi y GS
A = GD.Ai3; b = GD.bi3
xj, fj = iterar(A, b, "j", es=1); xg, fg = iterar(A, b, "gs", es=1)
ej("Chapra 12.30 iterativo",
r"""
Las corrientes de malla de un circuito cumplen
\[
60I_1-40I_2=200,\qquad -40I_1+150I_2-100I_3=0,\qquad -100I_2+130I_3=230.
\]
Resuelva con Jacobi y con Gauss-Seidel hasta $\varepsilon_s=1\%$ desde corrientes nulas. Compare el número de iteraciones y explique la diferencia.
""", CH + "problema 12.30, p. 266.",
r"""
Dominancia: """ + dominancia(A) + r""" (estricta en las tres filas).

Jacobi:
""" + tabla_iter(fj, 3, "ea", max_filas=7).replace("$x_{", "$I_{") + r"""
Gauss-Seidel:
""" + tabla_iter(fg, 3, "ea", max_filas=7).replace("$x_{", "$I_{") + r"""
Solución exacta: $I=(""" + ", ".join(num(v) for v in np.linalg.solve(A, b)) + r""")$ A. Jacobi necesita """ + str(len(fj)) + r""" iteraciones y Gauss-Seidel """ + str(len(fg)) + r""". La dominancia es débil ($150>140$, $130>100$), por eso la convergencia es lenta; Gauss-Seidel, al usar los valores nuevos, converge más o menos el doble de rápido ($\rho(T_g)=\rho(T_j)^2$ para matrices tridiagonales: """ + num(radio_espectral(A, "gs")[0]) + " frente a " + num(radio_espectral(A, "j")[0]) + r""").
""")

if __name__ == "__main__":
    GD.escribir(EJ, BANCO, "linIter", "Sistemas de ecuaciones lineales: métodos iterativos",
                {"basico": [1, 2, 3, 4, 5], "intermedio": [6, 7, 8, 9, 10], "avanzado": [11, 12, 13, 14],
                 "codigo": [15, 16, 17, 18], "aplicacion": [19, 20, 21, 22]}, nombre_script="gen_iterativos.py")
    print(len(EJ), "ejercicios")
