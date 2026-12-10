# Épsilon de máquina y menor número positivo (doble precisión)
import numpy as np

def epsilon_maquina():
    eps = 1.0
    while 1.0 + eps > 1.0:     # mientras 1 + eps se distinga de 1
        eps = eps / 2.0
    return 2.0 * eps           # último valor que sí se distinguía

def minimo_positivo():
    x = 1.0
    while x / 2.0 > 0.0:       # mientras la mitad no sea cero
        x = x / 2.0
    return x

eps = epsilon_maquina()
xmin = minimo_positivo()
print(f"épsilon calculado = {eps:.6e}")
print(f"épsilon de numpy  = {np.finfo(float).eps:.6e}")
print(f"x mínimo calculado = {xmin:.6e}  (subnormal)")
print(f"mínimo normal numpy = {np.finfo(float).tiny:.6e}")
