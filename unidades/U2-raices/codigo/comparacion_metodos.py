"""Unidad 2 · Raíces de ecuaciones · Comparación de los métodos.

Resuelve f(x) = exp(-x) - x con los seis métodos de la unidad y el mismo
criterio de parada: error aproximado menor que es = 0.00005 % (6 cifras
significativas, criterio de Scarborough). En Newton y en las secantes se
desactiva la prueba del residuo (ftol grande) para que todos usen solo es.
"""
import math

from biseccion import biseccion
from falsa_posicion import falsa_posicion
from punto_fijo import punto_fijo
from newton_raphson import newton_raphson
from secante import secante
from secante_modificada import secante_modificada


def f(x):
    return math.exp(-x) - x


def df(x):
    return -math.exp(-x) - 1


def g(x):                      # forma x = g(x) para punto fijo
    return math.exp(-x)


X_VERDADERA = 0.56714329040978
ES = 0.00005                   # porcentaje

resultados = [
    ("Biseccion [0, 1]", biseccion(f, 0, 1, es=ES)),
    ("Falsa posicion [0, 1]", falsa_posicion(f, 0, 1, es=ES)),
    ("Punto fijo x0 = 0", punto_fijo(g, 0, es=ES, imax=100)),
    ("Newton-Raphson x0 = 0", newton_raphson(f, df, 0, tol_x=ES, tol_f=1e9)),
    ("Secante x-1 = 0, x0 = 1", secante(f, 0, 1, es=ES, ftol=1e9)),
    ("Secante modificada x0 = 1", secante_modificada(f, 1, d=0.01, es=ES, ftol=1e9)),
]

if __name__ == "__main__":
    print(f"{'Metodo':27s} {'raiz':>12s} {'iter':>5s} {'et (%)':>10s}")
    for nombre, (raiz, iteraciones, ea) in resultados:
        et = abs(X_VERDADERA - raiz) / X_VERDADERA * 100
        print(f"{nombre:27s} {raiz:12.9f} {iteraciones:5d} {et:10.2e}")
