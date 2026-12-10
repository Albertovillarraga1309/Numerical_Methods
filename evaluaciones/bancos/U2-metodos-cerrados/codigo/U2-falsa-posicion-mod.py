# Falsa posicion modificada (Chapra, fig. 5.15) con grafica de errores
import matplotlib.pyplot as plt

def falsa_posicion_mod(f, xl, xu, x_verdadera, et_meta=0.01, imax=100):
    fl, fu = f(xl), f(xu)
    il = iu = 0     # veces seguidas que cada extremo no cambia
    xr = xl
    ea_l, et_l = [], []
    print(" it         xr     ea (%)     et (%)")
    for it in range(1, imax + 1):
        xr_ant = xr
        xr = xu - fu * (xl - xu) / (fl - fu)
        fr = f(xr)
        ea = abs((xr - xr_ant) / xr) * 100 if it > 1 else float("nan")
        et = abs((x_verdadera - xr) / x_verdadera) * 100
        ea_l.append(ea); et_l.append(et)
        print(f"{it:3d} {xr:10.6f} {ea:10.4f} {et:10.4f}")
        if fl * fr < 0:               # la raiz esta a la izquierda
            xu, fu = xr, fr
            iu = 0; il += 1
            if il >= 2:
                fl /= 2               # se reduce el extremo estancado
        elif fl * fr > 0:
            xl, fl = xr, fr
            il = 0; iu += 1
            if iu >= 2:
                fu /= 2
        if et < et_meta:
            break
    return xr, ea_l, et_l

f = lambda x: x**10 - 1
xr, ea, et = falsa_posicion_mod(f, 0, 1.3, x_verdadera=1.0)
k = range(1, len(et) + 1)
plt.semilogy(k, ea, "o-", label=r"$\varepsilon_a$ (%)")
plt.semilogy(k, et, "s-", label=r"$\varepsilon_t$ (%)")
plt.xlabel("iteracion"); plt.ylabel("error (%)")
plt.legend(); plt.grid(True)
plt.savefig("errores_fp_modificada.png", dpi=150)
