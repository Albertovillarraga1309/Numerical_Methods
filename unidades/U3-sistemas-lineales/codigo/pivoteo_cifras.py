"""Unidad 3 · Sistemas lineales · Efecto del pivoteo con pocas cifras.

Reproduce el ejemplo 9.9 de Chapra y Canale (2015): la eliminación da
x2 = 2/3, que se guarda con k cifras significativas; después se despeja x1
de la primera ecuación del sistema, sin pivoteo y con pivoteo.
"""


def redondear(v, k):
    """Redondea v a k cifras significativas."""
    return float(f"{v:.{k - 1}e}")


x1_verdadero = 1 / 3
print("cifras  x2 guardado   x1 sin pivoteo  error (%)   x1 con pivoteo  error (%)")
for k in range(3, 8):
    x2 = redondear(2 / 3, k)
    x1_sin = (2.0001 - 3 * x2) / 0.0003      # ec. E9.9.1: pivote 0.0003
    x1_con = (1 - x2) / 1                    # ec. E9.9.2: pivote 1
    e_sin = abs(x1_sin - x1_verdadero) / x1_verdadero * 100
    e_con = abs(x1_con - x1_verdadero) / x1_verdadero * 100
    print(f"{k:5d}   {x2:<11.{k}g}  {x1_sin:12.7f}  {e_sin:10.4g}   {x1_con:12.7f}  {e_con:9.2g}")
