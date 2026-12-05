# Unidad U1 · Guía, capítulo 3: cuántos términos garantizan una tolerancia
# Usa la cota de Lagrange |R_n| <= max|f^(n+1)| |x - a|^(n+1) / (n+1)!
import math


def terminos_necesarios_exp(x, tol):
    """Menor n tal que la cota de R_n para e^x alrededor de 0 es < tol (x > 0).
    Como f^(n+1)(xi) = e^xi <= e^x para 0 < xi < x, la cota es e^x x^(n+1)/(n+1)!"""
    n = 0
    while math.exp(x) * x ** (n + 1) / math.factorial(n + 1) >= tol:
        n += 1
    return n


def taylor_exp(x, n):
    return sum(x ** k / math.factorial(k) for k in range(n + 1))


if __name__ == "__main__":
    x, tol = 1.0, 1e-6
    n = terminos_necesarios_exp(x, tol)
    cota = math.exp(x) * x ** (n + 1) / math.factorial(n + 1)
    real = abs(math.e - taylor_exp(x, n))
    print(f"Orden necesario n = {n} ({n + 1} términos)")
    print(f"Cota de Lagrange  = {cota:.3e}")
    print(f"Error real        = {real:.3e}")
