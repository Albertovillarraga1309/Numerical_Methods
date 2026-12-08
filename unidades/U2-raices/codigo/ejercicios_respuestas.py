# Unidad U2-raices · Respuestas de los ejercicios propuestos (capítulo 6 de la guía)
# Ejecutar:  python ejercicios_respuestas.py
# Usa las funciones de los programas de la unidad.

import math

from busqueda_incremental import busqueda_incremental
from biseccion import biseccion
from falsa_posicion import falsa_posicion
from punto_fijo import punto_fijo
from newton_raphson import newton_raphson
from secante import secante


def titulo(texto):
    print("\n" + texto)


# E1. Búsqueda incremental con raíces cercanas
titulo("E1: f(x) = x^3 - 4.95x^2 + 7.7775x - 3.918625 en [0, 4]")
f = lambda x: x**3 - 4.95 * x**2 + 7.7775 * x - 3.918625
for n in (4, 8, 20, 40):
    print(f"   n = {n:2d}: {[(round(a, 3), round(b, 3)) for a, b in busqueda_incremental(f, 0, 4, n)]}")
for a, b in busqueda_incremental(f, 0, 4, 400):
    print(f"   raiz = {biseccion(f, a, b, es=1e-10)[0]:.6f}")

# E2. Número de raíces de x - 2 sin x
titulo("E2: f(x) = x - 2 sin x en [-3, 3]")
f = lambda x: x - 2 * math.sin(x)
inter = busqueda_incremental(f, -3, 3, 60)
print("   subintervalos:", [(round(a, 2), round(b, 2)) for a, b in inter])
for a, b in inter:
    if f(a) * f(b) < 0:
        print(f"   raiz = {biseccion(f, a, b, es=1e-10)[0]:.6f}")

# E3. Bisección a mano y en Python
titulo("E3: f(x) = exp(x/2) - 3x en [0, 1]")
f = lambda x: math.exp(x / 2) - 3 * x
xl, xu, xr_ant = 0.0, 1.0, None
for i in range(1, 5):
    xr = (xl + xu) / 2
    ea = abs((xr - xr_ant) / xr) * 100 if xr_ant is not None else float("nan")
    print(f"   it {i}: xl = {xl:.6f} xu = {xu:.6f} xr = {xr:.6f} f(xr) = {f(xr):+.6f} ea = {ea:.3f} %")
    if f(xl) * f(xr) < 0:
        xu = xr
    else:
        xl = xr
    xr_ant = xr
r, it, ea = biseccion(f, 0, 1, es=0.01)
print(f"   es = 0.01 %: raiz = {r:.6f}, iteraciones = {it}, ea = {ea:.4f} %")
print(f"   raiz exacta (es=1e-12) = {biseccion(f, 0, 1, es=1e-12)[0]:.9f}")

# E4. Iteraciones necesarias
titulo("E4: intervalo [0, 4], error absoluto 1e-5")
n = math.log2(4 / 1e-5)
print(f"   log2(4/1e-5) = {n:.4f} -> n = {math.ceil(n)}")

# E5. Falsa posición, bisección y falsa posición modificada
titulo("E5: f(x) = x^4 - 3x - 2 en [1, 2]")
f = lambda x: x**4 - 3 * x - 2
print(f"   f(1) = {f(1)}, f(2) = {f(2)}")
for nombre, metodo in (("biseccion", biseccion), ("falsa posicion", falsa_posicion)):
    r, it, ea = metodo(f, 1, 2, es=0.001)
    print(f"   {nombre}: raiz = {r:.7f}, iteraciones = {it}, ea = {ea:.2e} %")
xr = falsa_posicion(f, 1, 2, es=1e-12)[0]
print(f"   raiz (es=1e-12) = {xr:.9f}")
xl, xu = 1.0, 2.0
for i in range(1, 4):
    xr = xu - f(xu) * (xl - xu) / (f(xl) - f(xu))
    print(f"   FP it {i}: xl = {xl:.6f} xu = {xu:.6f} xr = {xr:.6f} f(xr) = {f(xr):+.6f}")
    if f(xl) * f(xr) < 0:
        xu = xr
    else:
        xl = xr

# E6. Punto fijo: dos despejes de x - 0.5 cos x = 0
titulo("E6: x = 0.5 cos x  y  x = arccos(2x), x0 = 0.5")
ga = lambda x: 0.5 * math.cos(x)
r, it, ea = punto_fijo(ga, 0.5, es=0.001)
print(f"   ga: raiz = {r:.6f}, iteraciones = {it}, ea = {ea:.2e} %, g'(raiz) = {-0.5 * math.sin(r):.4f}")
x = 0.5
for i in range(1, 4):
    x = ga(x)
    print(f"      it {i}: x = {x:.6f}")
print(f"   gb'(raiz) = {-2 / math.sqrt(1 - 4 * r * r):.4f}")
x = 0.5
for i in range(1, 6):
    try:
        x = math.acos(2 * x)
        print(f"      gb it {i}: x = {x:.6f}")
    except ValueError:
        print(f"      gb it {i}: 2x = {2 * x:.4f} fuera de [-1, 1]: arccos no definido")
        break

# E7. Newton-Raphson y convergencia cuadrática
titulo("E7: f(x) = x^3 - 2x^2 - 5, x0 = 2")
f = lambda x: x**3 - 2 * x**2 - 5
df = lambda x: 3 * x**2 - 4 * x
d2f = lambda x: 6 * x - 4
r = newton_raphson(f, df, 3, tol_x=1e-14, tol_f=1e-13)[0]
x = 2.0
for i in range(1, 6):
    e_ant = r - x
    x = x - f(x) / df(x)
    print(f"   it {i}: x = {x:.10f}  E = {r - x:.3e}  E/E_ant^2 = {(r - x) / e_ant**2:.5f}")
print(f"   raiz = {r:.10f}, -f''/(2f') = {-d2f(r) / (2 * df(r)):.5f}")
print(f"   desde x0 = 0: f'(0) = {df(0)} -> division entre cero")
print(f"   desde x0 = 1: x1 = {1 - f(1) / df(1):.4f}")

# E8. Secante
titulo("E8: f(x) = x ln x - 1, x(-1) = 1, x0 = 2")
f = lambda x: x * math.log(x) - 1
xa, xb = 1.0, 2.0
for i in range(1, 4):
    xc = xb - f(xb) * (xa - xb) / (f(xa) - f(xb))
    print(f"   it {i}: x = {xc:.6f}  f = {f(xc):+.6f}")
    xa, xb = xb, xc
r, it, ea = secante(f, 1, 2, es=1e-6, ftol=1e-12)
print(f"   raiz = {r:.9f}, iteraciones = {it}")
dfx = lambda x: math.log(x) + 1
r2, it2, _ = newton_raphson(f, dfx, 2, tol_x=1e-6, tol_f=1e-12)
print(f"   Newton desde 2: {r2:.9f} en {it2} iteraciones")

# E9. Electrónica: frecuencia de corte de dos etapas RC en cascada
titulo("E9: |H| = 1/sqrt(2) para dos RC en cascada, R = 1 kohm, C = 100 nF")
f = lambda u: (1 - u**2)**2 + 9 * u**2 - 2          # u = w R C
print(f"   f(0) = {f(0)}, f(1) = {f(1)}")
r, it, ea = biseccion(f, 0, 1, es=0.01)
print(f"   biseccion es=0.01 %: u = {r:.6f}, iteraciones = {it}")
u = math.sqrt((-7 + math.sqrt(53)) / 2)
print(f"   exacto: u = {u:.6f}, fc = {u / (2 * math.pi * 1e3 * 100e-9):.2f} Hz")
print(f"   una sola etapa: fc = {1 / (2 * math.pi * 1e3 * 100e-9):.2f} Hz")
print(f"   n para error absoluto 1e-6 en u: {math.ceil(math.log2(1 / 1e-6))}")

# E10. Mecatrónica: ángulo de lanzamiento
titulo("E10: alcanzar (30 m, 2 m) con v = 20 m/s")
g, v, X, Y = 9.81, 20.0, 30.0, 2.0
f = lambda t: X * math.tan(t) - g * X**2 / (2 * v**2 * math.cos(t)**2) - Y
for g0, g1 in ((20, 30), (60, 70)):
    r, it, ea = secante(f, math.radians(g0), math.radians(g1), es=1e-6, ftol=1e-10)
    print(f"   desde {g0} y {g1} grados: theta = {math.degrees(r):.6f} grados, {it} iteraciones")
    t_vuelo = X / (v * math.cos(r))
    print(f"      tiempo de vuelo = {t_vuelo:.4f} s")
f45 = f(math.radians(45))
print(f"   f(45 grados) = {f45:.4f}")
# solución exacta con tan
k = g * X**2 / (2 * v**2)
disc = X**2 - 4 * k * (k + Y)
print(f"   exacto: {math.degrees(math.atan((X - math.sqrt(disc)) / (2 * k))):.6f}, "
      f"{math.degrees(math.atan((X + math.sqrt(disc)) / (2 * k))):.6f}")

# E11. Sistemas: tasa interna de retorno
titulo("E11: TIR de -1000, 300, 400, 500, 200")
flujos = [-1000, 300, 400, 500, 200]
vpn = lambda r: sum(c / (1 + r)**k for k, c in enumerate(flujos))
print(f"   VPN(0) = {vpn(0):.2f}, VPN(0.5) = {vpn(0.5):.4f}")
r, it, ea = biseccion(vpn, 0, 0.5, es=0.01)
print(f"   biseccion es=0.01 %: TIR = {r * 100:.4f} %, iteraciones = {it}")
r, it, ea = falsa_posicion(vpn, 0, 0.5, es=0.01)
print(f"   falsa posicion es=0.01 %: TIR = {r * 100:.4f} %, iteraciones = {it}")
print(f"   TIR (es=1e-12) = {biseccion(vpn, 0, 0.5, es=1e-12)[0] * 100:.6f} %")

# E12. Raíz triple
titulo("E12: f(x) = x^4 - 5x^3 + 6x^2 + 4x - 8 = (x - 2)^3 (x + 1), x0 = 3")
f = lambda x: x**4 - 5 * x**3 + 6 * x**2 + 4 * x - 8
df = lambda x: 4 * x**3 - 15 * x**2 + 12 * x + 4
d2f = lambda x: 12 * x**2 - 30 * x + 12
pasos = {
    "estandar": lambda x: x - f(x) / df(x),
    "m = 3": lambda x: x - 3 * f(x) / df(x),
    "ec. 6.16": lambda x: x - f(x) * df(x) / (df(x)**2 - f(x) * d2f(x)),
}
for nombre, paso in pasos.items():
    x, hist = 3.0, []
    for i in range(1, 41):
        if df(x) == 0 or f(x) == 0:
            break
        x = paso(x)
        hist.append(x)
        if abs(x - 2) < 1e-6:
            break
    print(f"   {nombre}: primeras {[round(h, 6) for h in hist[:3]]}, "
          f"|x - 2| < 1e-6 en {len(hist)} iteraciones (x = {x:.8f})")
x = 3.0
for i in range(1, 11):
    x = pasos["estandar"](x)
print(f"   estandar tras 10 iteraciones: x = {x:.6f}", end="")
x, errores = 3.0, []
for i in range(1, 12):
    x = pasos["estandar"](x)
    errores.append(x - 2)
print(f" -> E10/E9 = {errores[9] / errores[8]:.4f}, E11/E10 = {errores[10] / errores[9]:.4f}")
