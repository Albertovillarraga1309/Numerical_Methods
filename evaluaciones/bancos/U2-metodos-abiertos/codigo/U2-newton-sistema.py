# Newton-Raphson para dos ecuaciones no lineales u(x,y)=0, v(x,y)=0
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

# Prueba: u = x^2 + xy - 10,  v = y + 3xy^2 - 57, desde (1.5, 3.5)
u = lambda x, y: x**2 + x*y - 10
v = lambda x, y: y + 3*x*y**2 - 57
ux = lambda x, y: 2*x + y
uy = lambda x, y: x
vx = lambda x, y: 3*y**2
vy = lambda x, y: 1 + 6*x*y
x, y, it = newton2(u, v, ux, uy, vx, vy, 1.5, 3.5)
print(f"x = {x:.6f}, y = {y:.6f} en {it} iteraciones")
