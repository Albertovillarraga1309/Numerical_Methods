# Unidad U2-raices · Funciones de raíces de SciPy (para comparar con los programas propios)
# Ejecutar:  python scipy_raices.py

import math

from scipy.optimize import brentq, newton


def f(x):
    return math.exp(-x) - x


def df(x):
    return -math.exp(-x) - 1


raiz, info = brentq(f, 0, 1, xtol=1e-12, full_output=True)
print(f"brentq   : raiz = {raiz:.12f}, iteraciones = {info.iterations}, "
      f"evaluaciones de f = {info.function_calls}")

raiz, info = newton(f, 0.0, fprime=df, tol=1e-12, full_output=True)
print(f"Newton   : raiz = {raiz:.12f}, iteraciones = {info.iterations}")

raiz, info = newton(f, 1.0, x1=0.0, tol=1e-12, full_output=True)   # sin fprime: secante
print(f"Secante  : raiz = {raiz:.12f}, iteraciones = {info.iterations}")
