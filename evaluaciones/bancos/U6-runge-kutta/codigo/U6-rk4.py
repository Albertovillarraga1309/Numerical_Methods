# Método clásico de Runge-Kutta de cuarto orden (Chapra, problema 25.14)
import numpy as np

def rk4(f, x0, y0, xf, h):
    """Runge-Kutta clásico de cuarto orden (Chapra, ec. 25.40).
    y0 puede ser un número (una EDO) o una lista/arreglo (sistema).
    Devuelve los nodos x y una matriz y con una fila por nodo."""
    if h <= 0 or xf <= x0:
        raise ValueError("se requiere h > 0 y xf > x0")
    n = round((xf - x0) / h)
    if abs(x0 + n * h - xf) > 1e-9:
        raise ValueError("(xf - x0) debe ser múltiplo de h")
    x = x0 + h * np.arange(n + 1)
    y = np.zeros((n + 1, np.size(y0)))
    y[0] = y0
    for i in range(n):
        k1 = np.asarray(f(x[i], y[i]))                       # inicio
        k2 = np.asarray(f(x[i] + h / 2, y[i] + k1 * h / 2))  # punto medio, con k1
        k3 = np.asarray(f(x[i] + h / 2, y[i] + k2 * h / 2))  # punto medio, con k2
        k4 = np.asarray(f(x[i] + h, y[i] + k3 * h))          # final, con k3
        y[i + 1] = y[i] + (k1 + 2 * k2 + 2 * k3 + k4) / 6 * h
    return x, y


# Ejemplo 25.7a: polinomio de cuarto grado; RK4 debe ser exacto
f = lambda x, y: -2 * x**3 + 12 * x**2 - 20 * x + 8.5
exacta = lambda x: -0.5 * x**4 + 4 * x**3 - 10 * x**2 + 8.5 * x + 1
x, y = rk4(f, 0, 1, 4, 0.5)
print("Ejemplo 25.7a (h = 0.5)")
for xi, yi in zip(x, y[:, 0]):
    print(f"{xi:4.1f}  RK4 = {yi:9.5f}   exacta = {exacta(xi):9.5f}")

# Ejemplo 25.7b: un paso, mostrando las pendientes
g = lambda x, y: 4 * np.exp(0.8 * x) - 0.5 * y
h, y0 = 0.5, 2.0
k1 = g(0, y0)
k2 = g(h / 2, y0 + k1 * h / 2)
k3 = g(h / 2, y0 + k2 * h / 2)
k4 = g(h, y0 + k3 * h)
print("\nEjemplo 25.7b: k1 =", round(k1, 6), " k2 =", round(k2, 6),
      " k3 =", round(k3, 6), " k4 =", round(k4, 6))
x, y = rk4(g, 0, 2, 0.5, 0.5)
yv = 4 / 1.3 * (np.exp(0.4) - np.exp(-0.25)) + 2 * np.exp(-0.25)
print(f"y(0.5) RK4 = {y[-1, 0]:.6f}   verdadero = {yv:.6f}")
