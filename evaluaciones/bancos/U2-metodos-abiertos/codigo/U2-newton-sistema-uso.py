# Uso de newton2 (programa anterior) en dos sistemas, con es = 0.01 %
# newton2: misma funcion del programa del problema anterior
def newton2(u, v, ux, uy, vx, vy, x, y, es=0.01, imax=50):
    """Entradas: funciones u, v y sus derivadas parciales, valores
    iniciales x, y, tolerancia es (%) e imax.
    Salidas: x, y, iteraciones."""
    print(" i           x           y    ea (%)")
    for it in range(1, imax + 1):
        J = ux(x, y) * vy(x, y) - uy(x, y) * vx(x, y)  # jacobiano
        if J == 0:
            raise ZeroDivisionError("jacobiano nulo")
        U, V = u(x, y), v(x, y)
        dx = (-U * vy(x, y) + V * uy(x, y)) / J
        dy = (-V * ux(x, y) + U * vx(x, y)) / J
        x, y = x + dx, y + dy
        ea = max(abs(dx / x), abs(dy / y)) * 100
        print(f"{it:2d} {x:11.6f} {y:11.6f} {ea:9.2e}")
        if ea < es:
            break
    return x, y, it


# a) y = -x^2 + x + 0.75,  y + 5xy = x^2,  desde (1.2, 1.2)
u = lambda x, y: -x**2 + x + 0.75 - y
v = lambda x, y: y + 5*x*y - x**2
x, y, it = newton2(u, v,
                   lambda x, y: -2*x + 1, lambda x, y: -1.0,
                   lambda x, y: 5*y - 2*x, lambda x, y: 1 + 5*x,
                   1.2, 1.2)
print(f"a) x = {x:.6f}, y = {y:.6f}  ({it} iteraciones)")

# b) (x-4)^2 + (y-4)^2 = 5,  x^2 + y^2 = 16: dos cortes
u = lambda x, y: (x - 4)**2 + (y - 4)**2 - 5
v = lambda x, y: x**2 + y**2 - 16
for x0, y0 in [(2.0, 3.5), (3.5, 2.0)]:   # valores leidos de la grafica
    x, y, it = newton2(u, v,
                       lambda x, y: 2*(x - 4), lambda x, y: 2*(y - 4),
                       lambda x, y: 2*x, lambda x, y: 2*y, x0, y0)
    print(f"b) x = {x:.6f}, y = {y:.6f}  ({it} iteraciones)")
