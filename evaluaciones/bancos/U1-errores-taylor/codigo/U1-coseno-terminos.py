# Términos de la serie de Maclaurin de cos(x) para 8 cifras significativas
import math

def coseno_maclaurin(x, cifras=8, maxit=50):
    es = 0.5 * 10**(2 - cifras)          # criterio de Scarborough en %
    suma, anterior = 0.0, None
    for n in range(maxit):
        suma += (-1)**n * x**(2 * n) / math.factorial(2 * n)
        if anterior is not None:
            ea = abs((suma - anterior) / suma) * 100
            print(f"{n + 1:2d} términos: cos = {suma:.10f}, ea = {ea:.3e} %")
            if ea < es:
                return suma, n + 1
        anterior = suma
    return suma, maxit

x = 0.3 * math.pi
aprox, terminos = coseno_maclaurin(x)
print(f"es = {0.5 * 10**(2 - 8):.1e} %")
print(f"términos necesarios = {terminos}")
print(f"aproximación    = {aprox:.10f}")
print(f"valor verdadero = {math.cos(x):.10f}")
