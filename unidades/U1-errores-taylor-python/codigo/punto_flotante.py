# Unidad U1 · Material adicional: representación en punto flotante y redondeo
import math
import sys

# 1) Épsilon de máquina: el menor eps tal que 1 + eps > 1 en doble precisión
eps = 1.0
while 1.0 + eps / 2 > 1.0:
    eps /= 2
print("Épsilon calculado     :", eps)
print("sys.float_info.epsilon:", sys.float_info.epsilon)

# 2) 0.1 no tiene representación binaria exacta
print("0.1 + 0.2 == 0.3 ?    :", 0.1 + 0.2 == 0.3)
print("0.1 + 0.2             :", repr(0.1 + 0.2))
print("Comparación correcta  :", math.isclose(0.1 + 0.2, 0.3))

# 3) Acumulación del redondeo: sumar 0.1 un millón de veces
suma = 0.0
for _ in range(1_000_000):
    suma += 0.1
print("Suma de 10^6 veces 0.1:", repr(suma), " error:", abs(suma - 100000.0))

# 4) Límites del formato
print("Máximo float          :", sys.float_info.max)
print("Desbordamiento        :", sys.float_info.max * 10)      # inf
print("Mínimo normalizado    :", sys.float_info.min)


# 5) Cancelación catastrófica: e^(-20) con la serie de Maclaurin
def exp_serie(x, n_terminos=150):
    suma, termino = 1.0, 1.0
    for n in range(1, n_terminos):
        termino *= x / n
        suma += termino
    return suma


directo = exp_serie(-20.0)
reciproco = 1.0 / exp_serie(20.0)
real = math.exp(-20.0)
print("e^-20 real            :", real)
print("Serie con x = -20     :", directo, f" error {abs(directo - real) / real * 100:.1f} %")
print("1 / serie con x = 20  :", reciproco, f" error {abs(reciproco - real) / real * 100:.2e} %")
