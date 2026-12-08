# Unidad U2-raices · Falsa posición modificada
# Este archivo se muestra en las diapositivas con \codigo[firstline=..,lastline=..]{...}.
# Si cambia el número de líneas, actualice firstline/lastline en diapositivas.tex.

def falsa_pos_mod(f, xl, xu, es=0.01, imax=50):
    it = 0
    fl, fu = f(xl), f(xu)
    if fl * fu > 0:
        raise ValueError("No hay cambio de signo")
    il, iu = 0, 0
    xr = xl
    ea = float("inf")
    while True:
        xrold = xr
        xr = xu - fu * (xl - xu) / (fl - fu)
        fr = f(xr)
        it += 1
        if xr != 0:
            ea = abs((xr - xrold) / xr) * 100
        else:
            ea = float("inf")
        test = fl * fr
        if test < 0:
            xu, fu = xr, fr
            iu, il = 0, il + 1
            if il >= 2: fl /= 2
        elif test > 0:
            xl, fl = xr, fr
            il, iu = 0, iu + 1
            if iu >= 2: fu /= 2
        else:
            ea = 0
        if ea < es or it >= imax:
            break
    return xr


if __name__ == "__main__":
    # Ejemplo 6 de las diapositivas: f(x) = x^10 - 1 en [0, 1.3]
    from biseccion import biseccion
    from falsa_posicion import falsa_posicion

    def f(x):
        return x**10 - 1

    for nombre, metodo in [("Biseccion", biseccion),
                           ("Falsa posicion", falsa_posicion)]:
        raiz, it, ea = metodo(f, 0, 1.3, es=0.01, max_iter=1000)
        print(f"{nombre:28s} raiz = {raiz:.6f}  iteraciones = {it}")
    contador = {"n": 0}

    def f_contada(x):
        contador["n"] += 1
        return f(x)

    raiz = falsa_pos_mod(f_contada, 0, 1.3, es=0.01, imax=1000)
    # cada iteracion evalua f una vez; las 2 primeras evaluaciones son f(xl) y f(xu)
    print(f"{'Falsa posicion modificada':28s} raiz = {raiz:.6f}  "
          f"iteraciones = {contador['n'] - 2}")
