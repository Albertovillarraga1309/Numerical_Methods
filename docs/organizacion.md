---
title: "Organización del repositorio de diapositivas Numerical_Methods (GitHub y Overleaf)"
date: "Versión 2 · 5 de diciembre de 2026"
lang: es
---

# Estado

La reorganización está hecha en el pull request [PR 1](https://github.com/Albertovillarraga1309/Numerical_Methods/pull/1), en la rama `claude/project-thread-m9fs7m`. Está lista para fusionar: no tiene conflictos.

`main` y Overleaf siguen sin cambios hasta que usted fusione el PR.

Decisiones que ya tomó:

- Las presentaciones son iguales para las dos universidades. Solo cambian el logo, el color y los datos de la portada.
- El temario tiene 7 unidades comunes; optimización queda como unidad extra.
- Se eliminan los temas de la UNAL y la UAN.
- Las evaluaciones no van en este repositorio, porque es público.

# Estructura final

```
Numerical_Methods/
|-- config.tex                 <- ÚNICO archivo para cambiar universidad y unidades
|-- curso.tex                  <- documento principal (Main document en Overleaf)
|-- compilar.sh                <- genera los PDF de USTA y Unillanos de una vez
|-- README.md                  <- instrucciones y convenciones
|-- requirements.txt           <- numpy, scipy, matplotlib, sympy, pandas, jupyter
|-- .gitignore
|-- estilos/
|   |-- preambulo.tex          <- paquetes comunes
|   |-- comunes.tex            <- portada, cierre, estilo de código, cajas
|   |-- institucion-USTA.tex
|   |-- institucion-UNILLANOS.tex
|   `-- logos/  USTA/  UNILLANOS/  python-logo.png
`-- unidades/
    |-- U1-errores-taylor-python/   diapositivas.tex, img/, codigo/, material/
    |-- U2-raices/
    |-- U3-sistemas-lineales/       (aún vacía)
    |-- U4-ajuste-interpolacion/
    |-- U5-derivacion-integracion/
    |-- U6-edo/
    |-- U7-edp/
    `-- extra-optimizacion/
```

Se eliminan: `main.tex`, `Alberto_USTA.tex`, `Alberto_Unillanos.tex`, la carpeta `0-theme/` (incluidos UNAL y UAN) y el archivo vacío «Codigos en python». Los archivos se movieron con `git mv`, así que conservan su historial.

# Cambiar de universidad

En `config.tex`:

```latex
\providecommand{\universidad}{USTA}     % USTA | UNILLANOS
\providecommand{\unidades}{2}           % p. ej. 1,2,3 ; X = optimización
```

Cambie `USTA` por `UNILLANOS`, o al revés, y recompile. Con eso cambian el color de los títulos, la barra de progreso, los enlaces, el código y las cajas de definición, además del logo, la universidad, la facultad y el cargo de la portada.

Las unidades se incluyen siempre en el orden del temario.

En el computador, el script genera los PDF sin modificar `config.tex`:

```bash
./compilar.sh                   # pdf/curso-USTA.pdf y pdf/curso-UNILLANOS.pdf
./compilar.sh UNILLANOS 1,2,3   # solo Unillanos, unidades 1 a 3
```

![USTA a la izquierda, Unillanos a la derecha](comparacion-usta-unillanos.png)

# Colores y logos

| Universidad | Color | Fuente | Logos |
|---|---|---|---|
| USTA | `#004387` | Azul del escudo oficial. No encontré un manual de marca público. | Oficiales de alta resolución (escudo y versiones horizontal y vertical) |
| Unillanos | RGB 227, 6, 29 (Pantone 485C, CMYK 0/100/100/0) | [Manual MN-COM-02 v03 (01/02/2021)](https://sig.unillanos.edu.co/phocadownload/MN-COM-02%20MANUAL%20DE%20IDENTIDAD%20VISUAL.pdf), sección 6.3 | Logo oficial de 225 px. La web y el manual no ofrecen uno más grande |

Los `blue` y `red` que quedan dentro de las unidades son colores de series en gráficas, no colores institucionales, así que se dejaron como estaban.

# Código Python por unidad

Los 29 bloques de código que estaban pegados en las diapositivas ahora son 16 archivos `.py`, y las diapositivas los leen con `\codigo[firstline=..,lastline=..]{ruta}`. El texto del PDF quedó idéntico.

| Unidad | Archivos |
|---|---|
| U1 | `euler_paracaidista.py`, `serie_exponencial.py`, `serie_coseno.py`, `diferencias_finitas.py` |
| U2 | `biseccion.py`, `falsa_posicion.py`, `falsa_posicion_modificada.py`, `punto_fijo.py`, `newton_raphson.py`, `secante.py`, `secante_modificada.py`, `muller.py`, `busqueda_incremental.py`, `newton_raices_multiples.py`, `comparacion_metodos.py`, `raices_polinomio.py` |
| Extra | `seccion_dorada.py`, `newton_optimizacion.py`, `descenso_retroceso.py`, `estudio_caso.py` |

Todos los archivos compilan. Algunas comprobaciones con datos de prueba:

- `biseccion.py` da una raíz de 14.8125 en 6 iteraciones.
- `euler_paracaidista.py` da 48.14 m/s en t = 12 s.

Los programas de la U1 piden datos con `input()`. `estudio_caso.py` es un esquema de la diapositiva y no se ejecuta solo.

Corrección hecha: en las series de e^x y cos(x), `while True:` tenía 5 espacios de sangría y no habría corrido. Ahora tiene 4.

Las unidades U3 a U7 todavía no tienen Python.

# Convenciones

- Carpetas e imágenes en español, en minúscula, sin espacios ni tildes y con guion: `exactitud-precision.png`.
- Archivos `.py` con guion bajo, para poder importarlos: `newton_raphson.py`.
- Cada unidad tiene `diapositivas.tex`, `img/`, `codigo/` y `material/`.
- Los talleres en notebook llevan el prefijo `taller-`.
- Para el color institucional, usar `ColorPrimario`.
- Mensajes de commit: `U2: agrega ejemplo de secante`.

# Pasos para usted

1. Revisar y fusionar el [PR 1](https://github.com/Albertovillarraga1309/Numerical_Methods/pull/1) en GitHub.
2. En Overleaf, abrir «slideshow» → Menu → GitHub → **Pull GitHub changes**.
3. En Overleaf → Menu: **Main document** = `curso.tex` y **Compiler** = **XeLaTeX**.
4. Editar `config.tex` para elegir la universidad y las unidades, y recompilar.

Los otros 10 proyectos de Overleaf con la etiqueta Numerical_Methods (Preparcial 2, Parcial 2026, Taller lineal, …) siguen separados del repositorio público.

# Pendiente (opcional)

- El código oficial del azul de la USTA, si lo tiene en algún manual.
- Un logo de Unillanos en alta resolución, que puede pedir a la oficina de comunicaciones.
- Contenido de la U3 (sistemas lineales) y Python para las unidades 3 a 7.
