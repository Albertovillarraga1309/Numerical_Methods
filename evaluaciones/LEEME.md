# Banco de ejercicios y sorteo por temática y dificultad

Un solo archivo principal (`actividad.tex`) produce talleres, preparciales y parciales para la USTA o para Unillanos, en versión de enunciado o de solucionario. Los ejercicios se sortean al azar dentro de cada nivel de dificultad.

## Carpetas

- `bancos/<temática>/ejercicios.tex`: los ejercicios con su solución (`\begin{solution}`).
- `bancos/<temática>/niveles.tex`: el número de cada ejercicio y su nivel. Hay cinco categorías excluyentes: `basico`, `intermedio`, `avanzado`, `codigo` y `aplicacion`. También están los ejercicios excluidos del sorteo.
- `actividades/*.tex`: una actividad por archivo. Define el tipo, el título, la semilla, los puntos por nivel y cuántos ejercicios sortear de cada banco.
- `motor/sorteo.tex`: el motor de sorteo, común a todas las temáticas.
- `motor/encabezado.tex`: el encabezado, el logo y las instrucciones según la universidad y el tipo de actividad.
- `generar.py`: genera los PDF de varios grupos de una vez.

## Uso en Overleaf

1. Abra `actividad.tex` y cambie los interruptores: `\Universidad` (USTA o UNILLANOS), `\ArchivoActividad`, `\Grupo` y `\Solucionario` (0 = enunciado, 1 = solucionario).
2. Compile con pdflatex.
3. Para otro grupo, cambie `\Grupo` y vuelva a compilar.

Con la misma semilla y el mismo grupo, el enunciado y el solucionario tienen los mismos ejercicios. Al final del solucionario aparece el control del sorteo: el banco, el número y el nivel de cada ejercicio.

## Uso en el computador (TeX Live o MiKTeX)

```
python3 generar.py actividades/taller-U2-metodos-cerrados.tex --universidad USTA --grupos 6
```

El comando deja en `salida/` un enunciado y un solucionario por grupo.

## Crear una actividad

Selección aleatoria por categoría:

```
\Sortear{U2-metodos-abiertos}{basico=2, intermedio=2, avanzado=1, codigo=1, aplicacion=1}
```

Selección manual (los números están en `niveles.tex`):

```
\Seleccionar{U2-metodos-abiertos}{3,7,12}
\Seleccionar[puntos-codigo=30]{U1-errores-taylor}{27}
```

Se pueden mezclar `\Seleccionar` y `\Sortear`; el sorteo nunca repite un ejercicio ya elegido en el mismo documento.

- Cada línea `\Sortear` toma ejercicios de un banco. Un parcial puede combinar varios bancos.
- `puntos-basico=20` (y equivalentes para los otros niveles) cambia el valor solo en esa línea. Los puntos van sobre 100 y la nota es puntos / 20. Los puntos deben ser enteros, porque la clase exam no acepta decimales.
- `excluir={3,7}` impide que salgan esos ejercicios. Úselo, por ejemplo, para que el parcial no repita los del taller (ver el control del sorteo del solucionario del taller).
- `incluir={5}` obliga a que salga ese ejercicio.
- `permitir-excluidos` deja entrar al sorteo los ejercicios excluidos del banco.
- Use una semilla distinta para el taller, el preparcial y el parcial.

## Semestre y semillas de los talleres

La semilla de cada taller es `\Semestre` (en `actividad.tex`, por ejemplo `20271` = 2027-1) seguida del código del
taller (`101` para U1, `201`–`203` para U2, …, `701`–`703` para U7): en 2027-1 el taller de métodos cerrados usa la
semilla 20271201. Al empezar otro semestre basta con cambiar `\Semestre` (por ejemplo a `20272`) para que todos los
talleres salgan con ejercicios distintos. También se puede pasar sin editar el archivo:
`python3 generar.py actividades/taller-U2-metodos-cerrados.tex --semestre 20272 --grupos 6`.
Con `\Grupo` = 0 (valor por defecto) sale la versión única del semestre, la misma para los tres programas; solo
cambia el encabezado de la institución. Con `\Grupo` = 1, 2, … sale una versión distinta por grupo de trabajo.
Los enunciados de los talleres (versión única) se publican solos en GitHub Pages (ver el README principal); los solucionarios, el
preparcial y el parcial no.

## Contenido de los bancos (2026-12-14)

| Banco | Total | Básico | Intermedio | Avanzado | Código | Aplicación | Excluidos |
|---|---|---|---|---|---|---|---|
| U1-errores-taylor | 30 | 9 | 5 | 4 | 4 | 8 | 0 |
| U2-metodos-abiertos | 34 | 11 | 8 | 6 | 5 | 4 | 0 |
| U2-metodos-cerrados | 33 | 6 | 8 | 4 | 6 | 9 | 0 |
| U2-raices-polinomios | 23 | 3 | 4 | 2 | 10 | 4 | 0 |
| U3-sistemas-directos | 33 | 6 | 10 | 6 | 5 | 6 | 0 |
| U3-sistemas-iterativos | 22 | 5 | 5 | 4 | 4 | 4 | 0 |
| U4-regresion | 28 | 6 | 6 | 5 | 5 | 6 | 0 |
| U4-interpolacion | 29 | 6 | 6 | 5 | 5 | 7 | 0 |
| U5-integracion | 29 | 6 | 6 | 5 | 5 | 7 | 0 |
| U5-derivacion | 27 | 5 | 5 | 5 | 5 | 7 | 0 |
| U6-euler-heun | 29 | 6 | 6 | 5 | 5 | 7 | 0 |
| U6-runge-kutta | 29 | 5 | 6 | 5 | 5 | 8 | 0 |
| U7-elipticas | 27 | 6 | 6 | 5 | 5 | 5 | 0 |
| U7-parabolicas | 31 | 6 | 7 | 6 | 6 | 6 | 0 |
| U7-hiperbolicas | 21 | 5 | 4 | 4 | 4 | 4 | 0 |

U1 a U7 están completas. Los bancos de U3 a U7 se generan con los scripts de `verificacion/U3/` (`gen_directos.py`, `gen_iterativos.py`), `verificacion/U4/` (`gen_regresion.py`, `gen_interpolacion.py`) `verificacion/U5/` (`gen_integracion.py`, `gen_derivacion.py`) `verificacion/U6/` (`gen_euler_heun.py`, `gen_runge_kutta.py`) y `verificacion/U7/` (`gen_elipticas.py`, `gen_parabolicas.py`, `gen_hiperbolicas.py`): no edite a mano sus `ejercicios.tex`; cambie el script y vuelva a ejecutarlo (requieren NumPy y SciPy; también ejecutan los programas de `codigo/` y guardan sus salidas). En U4-regresion se conservó la numeración de los ejercicios 1 a 14 del banco anterior; el 4 se reescribió para no remitir al libro y se corrigieron las cifras de los ejercicios 2, 4, 10, 11, 12 y 14. Los bancos de U5 siguen el alcance del syllabus USTA: trapecio, Simpson 1/3 y 3/8, datos desiguales y diferencias finitas, sin Romberg, cuadratura de Gauss, extrapolación de Richardson ni integrales múltiples. Los bancos de U6 cubren Euler, Heun, punto medio, Runge-Kutta de orden 2 y 4 y sistemas de EDO (incluidas las de segundo orden reescritas como sistema), sin linealización del péndulo, RK3 ni RK5. Los bancos de U7 cubren EDP elípticas (Laplace y Poisson por diferencias finitas, método de Liebmann, flujo de calor, fronteras con derivada e irregulares) y parabólicas (ecuación de calor con los métodos explícito, implícito simple y Crank-Nicolson, estabilidad, método de líneas y método IDA en placas) e hiperbólicas (ecuación de onda con el método explícito, condición CFL y fronteras con derivada); sus soluciones se calculan con NumPy.

## Agregar un banco nuevo

1. Cree `bancos/<temática>/ejercicios.tex` con un `\newcommand` por ejercicio. Use nombres únicos, por ejemplo `\gaussA`.
2. Cree `niveles.tex` con `\TituloBanco`, `\EjerciciosBanco`, los cinco `\NivelBanco` y `\ExcluidosBanco`. Cada ejercicio va en un solo nivel.
3. No use `verbatim` dentro de un ejercicio. Guarde el código en un archivo `.py` e insértelo con `\VerbatimInput{...}`.

## Fuentes y verificación

Cada ejercicio nuevo indica su fuente con `\Fuente{...}` (libro, problema y página verificada en el PDF). La fuente aparece solo en el solucionario. Los cálculos de las soluciones se verificaron con los scripts de la carpeta `verificacion/`.
