import math

def maclaurin_cos(x, es=0.000001, maxit=100):
    """
    Aproxima cos(x) usando la serie de Maclaurin.

    Parámetros:
        x     : valor en el cual se evalúa cos(x)
        es    : criterio de parada para el error relativo aproximado (%)
        maxit : número máximo de iteraciones

    Retorna:
        aprox : valor aproximado de cos(x)
        ea    : error relativo aproximado (%)
        it    : número total de iteraciones
        et    : error relativo verdadero (%)
    """

    suma = 0.0
    ea = float('inf')
    valor_anterior = None

    for n in range(maxit):
        termino = ((-1)**n) * (x**(2*n)) / math.factorial(2*n)
        suma += termino

        if valor_anterior is not None and suma != 0:
            ea = abs((suma - valor_anterior) / suma) * 100

        valor_anterior = suma

        if ea < es:
            break

    valor_verdadero = math.cos(x)

    if valor_verdadero != 0:
        et = abs((valor_verdadero - suma) / valor_verdadero) * 100
    else:
        et = abs(valor_verdadero - suma) * 100

    it = n + 1
    return suma, ea, it, et


## Ejemplo de uso
x = float(input("Ingrese el valor de x en radianes: "))

usar_default = input("¿Usar es=0.000001 y maxit=100? (s/n): ")
usar_default = usar_default.strip().lower()

if usar_default == "s":
    aprox, ea, it, et = maclaurin_cos(x)
else:
    es = float(input("Ingrese el criterio de paro es (%): "))
    maxit = int(input("Número máximo de iteraciones maxit: "))
    aprox, ea, it, et = maclaurin_cos(x, es, maxit)

print("\nResultados:")
print(f"cos(x) aproximado       = {aprox}")
print(f"error relativo aprox.   = {ea} %")
print(f"número de iteraciones   = {it}")
print(f"error relativo verdadero= {et} %")
print(f"valor exacto math.cos(x)= {math.cos(x)}")
