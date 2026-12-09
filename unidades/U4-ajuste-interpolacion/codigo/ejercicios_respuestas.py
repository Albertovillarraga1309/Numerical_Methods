"""Unidad 4 · Ajuste e interpolación · Respuestas de los ejercicios propuestos (capítulo 6 de la guía).

Ejecutar:  python ejercicios_respuestas.py
Usa las funciones de los programas de la unidad. Todos los datos son simulados.
"""
import contextlib
import io

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, curve_fit

from estadistica_descriptiva import estadisticos
from regresion_lineal import regresion_lineal
from regresion_polinomial import regresion_polinomial
from newton_interpolacion import diferencias_divididas, newton_int
from lagrange import lagrange
from spline_cubico import spline_natural, evaluar_spline
with contextlib.redirect_stdout(io.StringIO()):      # estos programas imprimen al importarse
    from regresion_multiple import minimos_cuadrados
    from vandermonde_inversa import coef_vandermonde

np.set_printoptions(precision=6, suppress=True)


def titulo(texto):
    print("\n" + texto)


# E1. Estadística y regresión lineal a mano
titulo("E1")
x = np.arange(1.0, 7.0)
y = np.array([2.1, 3.9, 6.2, 7.8, 10.1, 12.2])
media, St, sy, var, _, cv = estadisticos(y)
print(f"   media = {media:.6f}  s_y = {sy:.6f}  c.v. = {cv:.4f} %")
a0, a1, Sr, St, syx, r2 = regresion_lineal(x, y)
print(f"   sum x = {x.sum()}, sum y = {y.sum():.1f}, sum xy = {(x * y).sum():.1f}, sum x2 = {(x**2).sum()}")
print(f"   a1 = {a1:.6f}  a0 = {a0:.6f}  Sr = {Sr:.6f}  St = {St:.6f}  s_y/x = {syx:.6f}  r2 = {r2:.6f}")

# E2. Calibración de un sensor de temperatura (Electrónica)
titulo("E2")
T = np.array([20.0, 30, 40, 50, 60, 70])
V = np.array([201.0, 302, 398, 503, 597, 702])
a0, a1, Sr, St, syx, r2 = regresion_lineal(T, V)
print(f"   V = {a0:.4f} + {a1:.6f} T   s_y/x = {syx:.4f} mV   r2 = {r2:.6f}")
print(f"   T para V = 455 mV: {(455 - a0) / a1:.3f} °C")
b0, b1, *_ = regresion_lineal(V, T)
print(f"   regresión de T contra V: T = {b0:.4f} + {b1:.6f} V  ->  T(455) = {b0 + b1 * 455:.3f} °C")

# E3. Complejidad de un algoritmo (Sistemas): modelo de potencias
titulo("E3")
n = np.array([1000.0, 2000, 4000, 8000, 16000])
t = np.array([2.1, 8.5, 33.0, 135.0, 540.0])
A0, b, _, _, _, r2 = regresion_lineal(np.log10(n), np.log10(t))
alfa = 10**A0
print(f"   log t = {A0:.6f} + {b:.6f} log n   r2 = {r2:.6f}")
print(f"   t = {alfa:.4e} n^{b:.4f}   t(32000) = {alfa * 32000**b:.1f} ms")

# E4. Descarga de un condensador (Electrónica): modelo exponencial
titulo("E4")
tt = np.array([0.0, 1, 2, 3, 4, 5])
VV = np.array([5.00, 3.68, 2.70, 1.99, 1.47, 1.08])
c0, c1, _, _, _, r2 = regresion_lineal(tt, np.log(VV))
print(f"   ln V = {c0:.6f} + ({c1:.6f}) t   r2 = {r2:.6f}")
print(f"   V0 = {np.exp(c0):.4f} V   tau = {-1 / c1:.4f} ms")
p, _ = curve_fit(lambda t, V0, tau: V0 * np.exp(-t / tau), tt, VV, p0=[5, 3])
print(f"   curve_fit: V0 = {p[0]:.4f} V   tau = {p[1]:.4f} ms")

# E5. Eficiencia de un motor contra la carga: parábola
titulo("E5")
c = np.array([10.0, 20, 40, 60, 80, 100])
eta = np.array([55.0, 70, 82, 86, 85, 80])
a, syx, r2, Az, bz = regresion_polinomial(c, eta, 2)
print("   ecuaciones normales:\n", Az, "\n  ", bz)
print(f"   eta = {a[0]:.4f} + {a[1]:.6f} c + ({a[2]:.8f}) c^2   s_y/x = {syx:.4f}   r2 = {r2:.6f}")
cmax = -a[1] / (2 * a[2])
print(f"   máximo: c = {cmax:.2f} %   eta = {a[0] + a[1] * cmax + a[2] * cmax**2:.2f} %")

# E6. Temperatura de un motor (Mecatrónica): regresión múltiple
titulo("E6")
I = np.array([2.0, 4, 6, 8, 4, 6, 8, 2])
Ta = np.array([20.0, 20, 25, 25, 30, 30, 35, 35])
Tm = np.array([28.1, 37.9, 54.2, 67.8, 47.6, 59.1, 77.3, 42.8])
Z = np.column_stack([np.ones_like(I), I, Ta])
a, syx, r2, ZtZ, Zty = minimos_cuadrados(Z, Tm)
print("   [Z]^T[Z] =\n", ZtZ, "\n   [Z]^T{y} =", Zty)
print(f"   Tm = {a[0]:.4f} + {a[1]:.4f} I + {a[2]:.4f} Ta   s_y/x = {syx:.4f}   r2 = {r2:.6f}")
print(f"   Tm(I = 7 A, Ta = 28 °C) = {a[0] + 7 * a[1] + 28 * a[2]:.2f} °C")
print(f"   corriente máxima para Tm <= 80 °C con Ta = 35 °C: {(80 - a[0] - 35 * a[2]) / a[1]:.2f} A")

# E7. Tabla de un termopar (Electrónica): Newton
titulo("E7")
Tt = np.array([0.0, 100, 200, 300, 400])
mV = np.array([0.000, 4.096, 8.138, 12.209, 16.397])
print("   b0..b4 =", ", ".join(f"{v:.6e}" for v in diferencias_divididas(Tt, mV)[0]))
orden = [200.0, 300.0, 100.0, 400.0, 0.0]                 # puntos más cercanos a 250 primero
yo = mV[[2, 3, 1, 4, 0]]
yint, ea = newton_int(orden, yo, 250.0)
print("   f_n(250) grados 0..4:", yint)
print("   error estimado:", ea)
# Interpolación inversa: T para 10 mV con la cúbica por 100, 200, 300, 400
xs, ys = Tt[1:], mV[1:]
Tinv = brentq(lambda T: lagrange(xs, ys, T) - 10.0, 200, 300)
print(f"   T para 10 mV (cúbica 100-400): {Tinv:.3f} °C")

# E8. Newton a mano con raíz cuadrada
titulo("E8")
xr = np.array([4.0, 9.0, 16.0])
yr = np.sqrt(xr)
print("   diferencias divididas:", diferencias_divididas(xr, yr)[0])
yint, ea = newton_int(xr, yr, 7.0)
for k in (1, 2):
    print(f"   f{k}(7) = {yint[k]:.6f}  et = {abs(np.sqrt(7) - yint[k]) / np.sqrt(7) * 100:.4f} %")
yint4, _ = newton_int([4.0, 9.0, 16.0, 1.0], np.sqrt([4.0, 9.0, 16.0, 1.0]), 7.0)
print(f"   f3(7) con x = 1 agregado: {yint4[3]:.6f}  et = {abs(np.sqrt(7) - yint4[3]) / np.sqrt(7) * 100:.4f} %"
      f"  (sqrt(7) = {np.sqrt(7):.6f})")

# E9. Distancia de frenado (Mecatrónica): Lagrange e interpolación inversa
titulo("E9")
v = np.array([20.0, 40, 60, 80])
d = np.array([6.1, 16.3, 31.2, 51.0])
xs = v[1:]
for i in range(3):
    xj = [w for w in xs if w != xs[i]]
    print(f"   L{i}(50) = {np.prod([(50 - w) / (xs[i] - w) for w in xj]):.6f}")
print(f"   grado 2 (40, 60, 80): d(50) = {lagrange(v[1:], d[1:], 50.0):.6f} m")
print(f"   grado 3 (todos):      d(50) = {lagrange(v, d, 50.0):.6f} m")
cf, _ = coef_vandermonde(v[1:], d[1:])
print(f"   parábola: d = {cf[0]:.6f} + {cf[1]:.6f} v + {cf[2]:.8f} v^2")
r = np.roots([cf[2], cf[1], cf[0] - 40.0])
print(f"   d = 40 m -> raíces {r}; dentro de [40, 80]: v = {r[(r >= 40) & (r <= 80)][0]:.3f} km/h")

# E10. Runge en [-5, 5] y condición de Vandermonde
titulo("E10")
g = lambda x: 1 / (1 + x**2)
xx = np.linspace(-5, 5, 2001)
for m in (6, 10, 14):
    xe = np.linspace(-5, 5, m + 1)
    k = np.arange(m + 1)
    xc = 5 * np.cos((2 * k + 1) * np.pi / (2 * m + 2))
    ee = max(abs(g(t) - lagrange(xe, g(xe), t)) for t in xx)
    ec = max(abs(g(t) - lagrange(xc, g(xc), t)) for t in xx)
    _, cond = coef_vandermonde(xe, g(xe))
    print(f"   grado {m:2d}: error equiesp. = {ee:.4f}   Chebyshev = {ec:.4f}   cond(V) = {cond:.2e}")

# E11. Trazador cúbico natural a mano
titulo("E11")
xs = np.array([0.0, 1, 2, 3])
ys = np.array([1.0, 3, 2, 5])
d2 = spline_natural(xs, ys)
print("   f'' en los nodos:", d2)
for xe in (0.5, 1.5, 2.5):
    print(f"   x = {xe}: natural = {evaluar_spline(xs, ys, d2, xe):.6f}"
          f"   sujeto = {float(CubicSpline(xs, ys, bc_type='clamped')(xe)):.6f}"
          f"   polinomio cúbico = {lagrange(xs, ys, xe):.6f}")

# E12. Curva de descarga de una batería de litio (Electrónica)
titulo("E12")
soc = np.array([0.0, 10, 20, 40, 60, 80, 100])
Vb = np.array([3.00, 3.45, 3.60, 3.70, 3.80, 3.95, 4.20])
s = CubicSpline(soc, Vb, bc_type="natural")
print(f"   V(30) = {float(s(30)):.4f} V   V(90) = {float(s(90)):.4f} V   lineal: {np.interp(30, soc, Vb):.4f}, "
      f"{np.interp(90, soc, Vb):.4f}")
soc_375 = brentq(lambda q: s(q) - 3.75, 40, 60)
print(f"   SoC para 3.75 V: {soc_375:.2f} %   (lineal: {np.interp(3.75, Vb, soc):.2f} %)")
qq = np.linspace(20, 80, 6001)
k = np.argmin(s(qq, 1))
print(f"   pendiente mínima en [20, 80]: dV/dSoC = {float(s(qq[k], 1)) * 1000:.3f} mV/% en SoC = {qq[k]:.1f} %")
