# Unidad U1-errores-taylor-python · Serie de Maclaurin de cos(x) con error relativo
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

import math
import pandas as pd
from math import pi

def cos_maclaurin_aprox(x, tolerancia_percent):
    valor_real = math.cos(x)
    suma = 0.0
    n = 0
    errores = []
    while True:
        signo = (-1) ** n
        termino = signo * (x ** (2 * n)) / math.factorial(2 * n)
        suma_nueva = suma + termino
        et = abs((valor_real - suma_nueva) / valor_real) * 100
        if n == 0:
            ea = None
        else:
            ea = abs(termino / suma_nueva) * 100
        errores.append((n, termino, suma_nueva, ea, et))
        if ea is not None and ea < tolerancia_percent:
            break
        suma = suma_nueva
        n += 1
    return errores
# --- Entrada de datos desde el usuario ---
print("Aproximación de cos(x) usando la serie de Maclaurin")
x = eval(input("Ingrese x en radianes (puede usar pi, ej: pi/3): "))
tol = float(input("Ingrese la tolerancia de error relativo (%) (ej: 5): "))

resultados = cos_maclaurin_aprox(x, tol)

# --- Mostrar tabla de resultados ---
print("\nResultados:")
print(" n   Término        Aproximación     εa (%)       εt (%)")
print("-" * 60)
for n, term, aprox, ea, et in resultados:
    ea_str = "---    " if ea is None else f"{ea:10.5f}"
    print(f"{n:<2}  {term:12.6f}   {aprox:14.6f}   {ea_str:>8}   {et:10.5f}")
