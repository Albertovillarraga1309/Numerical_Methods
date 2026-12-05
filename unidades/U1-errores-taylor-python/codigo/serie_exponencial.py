# Unidad U1-errores-taylor-python · Serie de Maclaurin de e^x con error relativo
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

import math

def estimar_exponencial(x, tolerancia_percent):
    valor_real = math.exp(x)  # Valor verdadero de e^x
    estimacion = 1.0          # primer término: x^0 / 0! = 1
    termino = 1.0             # valor del término actual
    n = 1
    errores = []

    et = abs((valor_real - estimacion) / valor_real) * 100
    errores.append((0, estimacion, None, et))  # Paso inicial (n=0)
    while True:
        termino *= x / n
        nueva_estimacion = estimacion + termino
        ea = abs((termino / nueva_estimacion) * 100)           # error relativo aproximado
        et = abs((valor_real - nueva_estimacion) / valor_real) * 100  # error verdadero
        errores.append((n, nueva_estimacion, ea, et))

        if ea < tolerancia_percent:
            break

        estimacion = nueva_estimacion
        n += 1

    return nueva_estimacion, errores, valor_real
# ---- Entrada de datos interactiva ----
print("Estimación de e^x usando la serie de Maclaurin")
x = float(input("Ingrese el valor de x: "))
tol = float(input("Ingrese la tolerancia de error relativo (%) (ej: 0.05): "))
# ---- Cálculo y salida ----
aprox_final, pasos, real = estimar_exponencial(x, tol)

print(f"\nValor real: e^{x} ≈ {real:.8f}")
print(f"Aproximación final: {aprox_final:.8f}")
print("\nIteraciones:")
print(" n   estimación       εa (%)     εt (%)")
print("-" * 45)
for n, val, ea, et in pasos:
    ea_str = "---     0.5" if ea is None else f"{ea:8.5f}"
    print(f"{n:2d}   {val:.8f}   {ea_str}   {et:8.5f}")
