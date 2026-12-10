# Cinco metodos para 600x^4 - 550x^3 + 200x^2 - 20x - 1 = 0 en [0.1, 1]
import cmath

f = lambda x: 600*x**4 - 550*x**3 + 200*x**2 - 20*x - 1
df = lambda x: 2400*x**3 - 1650*x**2 + 400*x - 20
TOL = 1e-4                       # criterio: |p_n - p_(n-1)| < TOL

def biseccion(a, b):
    n = 0
    while True:
        n += 1
        p = a + (b - a) / 2
        if f(a) * f(p) > 0:
            a = p
        else:
            b = p
        if (b - a) / 2 < TOL:
            return p, n

def newton(p):
    for n in range(1, 100):
        q = p - f(p) / df(p)
        if abs(q - p) < TOL:
            return q, n
        p = q

def secante(p0, p1):
    for n in range(1, 100):
        p = p1 - f(p1) * (p1 - p0) / (f(p1) - f(p0))
        if abs(p - p1) < TOL:
            return p, n
        p0, p1 = p1, p

def falsa_posicion(a, b):
    p_ant = a
    for n in range(1, 1000):
        p = b - f(b) * (b - a) / (f(b) - f(a))
        if abs(p - p_ant) < TOL:
            return p, n
        if f(a) * f(p) > 0:
            a = p
        else:
            b = p
        p_ant = p

def muller(x0, x1, x2):
    for n in range(1, 100):
        h0, h1 = x1 - x0, x2 - x1
        d0, d1 = (f(x1) - f(x0)) / h0, (f(x2) - f(x1)) / h1
        a = (d1 - d0) / (h1 + h0)
        b = a * h1 + d1
        r = cmath.sqrt(b * b - 4 * a * f(x2))
        den = b + r if abs(b + r) >= abs(b - r) else b - r
        x3 = x2 - 2 * f(x2) / den
        if abs(x3 - x2) < TOL:
            return x3, n
        x0, x1, x2 = x1, x2, x3

resultados = [("biseccion [0.1, 1]", biseccion(0.1, 1)),
              ("Newton p0 = 0.1", newton(0.1)),
              ("secante 0.1, 1", secante(0.1, 1)),
              ("falsa posicion [0.1, 1]", falsa_posicion(0.1, 1)),
              ("Muller 0.1, 0.55, 1", muller(0.1, 0.55, 1)),
              ("Muller 0.1, 0.2, 0.3", muller(0.1, 0.2, 0.3))]
for nombre, (p, n) in resultados:
    print(f"{nombre:24s} p = {complex(p):.6f}  iteraciones = {n}")
