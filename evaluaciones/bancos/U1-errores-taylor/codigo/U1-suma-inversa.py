# Suma de 1/i^4 en precisión sencilla (float32), hacia adelante y hacia atrás
import math
import numpy as np

n = 10000
verdadero = math.pi**4 / 90

adelante = np.float32(0.0)
for i in range(1, n + 1):
    adelante = np.float32(adelante + np.float32(1.0) / np.float32(i)**4)

atras = np.float32(0.0)
for i in range(n, 0, -1):
    atras = np.float32(atras + np.float32(1.0) / np.float32(i)**4)

for nombre, valor in [("1 -> 10000", adelante), ("10000 -> 1", atras)]:
    et = abs(verdadero - float(valor)) / verdadero * 100
    print(f"{nombre}: f = {float(valor):.10f}   et = {et:.3e} %")
print(f"valor verdadero: {verdadero:.10f}")
