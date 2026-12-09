"""Unidad 4 · Ajuste de curvas · Estadística descriptiva de una muestra.

Las diapositivas y la guía leen este archivo por números de línea:
si cambia el número de líneas, actualice firstline/lastline.
Datos: tabla PT5.1 y ejemplo PT5.1 de Chapra y Canale (2015), coeficiente de expansión
térmica del acero [× 10^-6 in/(in·°F)].
"""
import numpy as np


def estadisticos(y):
    """Devuelve media, S_t, s_y, varianza, varianza (fórmula alterna) y c.v. (%)."""
    y = np.asarray(y, float)
    n = len(y)
    media = np.sum(y) / n
    St = np.sum((y - media) ** 2)      # suma total de cuadrados
    var = St / (n - 1)                 # n-1 grados de libertad
    var_alt = (np.sum(y**2) - np.sum(y)**2 / n) / (n - 1)  # equivalente
    sy = np.sqrt(var)
    cv = sy / media * 100
    return media, St, sy, var, var_alt, cv


if __name__ == "__main__":
    y = [6.495, 6.595, 6.615, 6.635, 6.485, 6.555,
         6.665, 6.505, 6.435, 6.625, 6.715, 6.655,
         6.755, 6.625, 6.715, 6.575, 6.655, 6.605,
         6.565, 6.515, 6.555, 6.395, 6.775, 6.685]
    media, St, sy, var, var_alt, cv = estadisticos(y)
    print(f"n = {len(y)}   Σy = {sum(y):.4f}")
    print(f"media      = {media:.6f}")
    print(f"S_t        = {St:.6f}")
    print(f"varianza   = {var:.6f}  (fórmula alterna: {var_alt:.6f})")
    print(f"s_y        = {sy:.6f}")
    print(f"c.v.       = {cv:.4f} %")
    print(f"np.std(y, ddof=1) = {np.std(y, ddof=1):.6f}")   # ddof=1: divide entre n-1
    # Si los datos son normales, media ± 2 s_y contiene cerca del 95 % de ellos
    print(f"media ± 2 s_y = [{media - 2*sy:.6f}, {media + 2*sy:.6f}]")
