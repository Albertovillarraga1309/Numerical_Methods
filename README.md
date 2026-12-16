# Métodos Numéricos · Diapositivas y código Python

Material común para **Universidad Santo Tomás (Villavicencio)** y **Universidad de los Llanos**.
El contenido es el mismo; solo cambian logo, colores y datos de la portada.

## Cambiar de universidad (Overleaf)
1. Abrir `config.tex`.
2. Cambiar `\providecommand{\universidad}{USTA}` por `UNILLANOS` (o al revés).
3. Elegir las unidades en `\providecommand{\unidades}{2}` (p. ej. `1,2,3`).
4. La primera vez: Menu → Main document = `curso.tex`, Compiler = **XeLaTeX**.
5. Recompilar.

## Compilar en el computador (ambas universidades a la vez)
```bash
./compilar.sh                  # USTA y UNILLANOS → pdf/curso-USTA.pdf, pdf/curso-UNILLANOS.pdf
./compilar.sh UNILLANOS 1,2,3  # solo Unillanos, unidades 1 a 3
```

## Guías y material adicional (PDF aparte)
Cada unidad puede tener documentos en `material/` (guía paso a paso, material adicional). Usan el mismo
interruptor de `config.tex` y se compilan con XeLaTeX desde la raíz:
```bash
./compilar-material.sh                  # todos, USTA y UNILLANOS → pdf/material/<universidad>/
./compilar-material.sh UNILLANOS guia   # solo Unillanos, solo las guías
```
En Overleaf: Menu → Main document = el archivo de `material/` que se quiere compilar (por ejemplo
`unidades/U1-errores-taylor-python/material/guia-U1.tex`), Compiler = XeLaTeX. Después se vuelve a poner `curso.tex`.

## Guía del proyecto integrador
Plantilla única para Electrónica (Unillanos), Sistemas y Mecatrónica (USTA); cada semestre solo se cambia
`proyecto-integrador/programas/<programa>/opciones.tex`. Ver [proyecto-integrador/LEEME.md](proyecto-integrador/LEEME.md).
```bash
./compilar-proyecto.sh   # -> pdf/proyecto-integrador/
```

## Publicación automática para Moodle (GitHub Pages)
Cada vez que llegan cambios a `main` (por ejemplo, con **Menu → GitHub → Push Overleaf changes to GitHub**
en Overleaf), GitHub Actions compila todo con `compilar-sitio.sh` y publica los PDF en enlaces fijos:
```
https://albertovillarraga1309.github.io/Numerical_Methods/                       ← índice con todos los enlaces
https://albertovillarraga1309.github.io/Numerical_Methods/unidad2/diapositivas-USTA.pdf
https://albertovillarraga1309.github.io/Numerical_Methods/unidad2/guia-UNILLANOS.pdf
https://albertovillarraga1309.github.io/Numerical_Methods/curso-completo-USTA.pdf
https://albertovillarraga1309.github.io/Numerical_Methods/proyecto-integrador/guia-proyecto-sistemas.pdf
```
En Moodle se agrega cada enlace **una sola vez** como recurso *URL*; después siempre muestra la última versión.
- Overleaf no sincroniza solo: el clic de *Push* es el único paso manual.
- Tarda unos 15–25 min en compilar y publicar (pestaña **Actions** del repositorio).
- **Copia fija de un semestre:** Actions → *Publicar PDF* → *Run workflow* → escribir el semestre (p. ej. `2027-1`).
  Queda un Release `material-2027-1` con todos los PDF de ese momento.
- **Talleres:** se publican solo los **enunciados**, uno por temática e institución, igual para Sistemas,
  Mecatrónica y Electrónica, p. ej. `…/unidad2/taller-metodos-cerrados-USTA.pdf`. El sorteo depende del semestre:
  `\Semestre` en `evaluaciones/actividad.tex` (20271 = 2027-1); cada semestre se cambia ese número y salen talleres distintos.
- Los **solucionarios, preparciales y parciales no** se publican en la página.
- Activación (una sola vez): Settings → Pages → Build and deployment → Source: **GitHub Actions**.

## Estructura
```
config.tex          ← interruptor: universidad y unidades
curso.tex           ← documento principal
estilos/            ← preámbulo, estilos comunes, un archivo por universidad, logos
unidades/U#-tema/   ← diapositivas.tex, img/, codigo/ (.py), material/
```

## Temario unificado (7 unidades)
| # | Carpeta | Tema |
|---|---------|------|
| 1 | `U1-errores-taylor-python` | Errores, serie de Taylor e introducción a Python |
| 2 | `U2-raices` | Raíces de ecuaciones |
| 3 | `U3-sistemas-lineales` | Sistemas de ecuaciones lineales |
| 4 | `U4-ajuste-interpolacion` | Ajuste de curvas e interpolación |
| 5 | `U5-derivacion-integracion` | Derivación e integración numérica |
| 6 | `U6-edo` | Ecuaciones diferenciales ordinarias |
| 7 | `U7-edp` | Ecuaciones diferenciales parciales |
| X | `extra-optimizacion` | Optimización (complementaria) |

## Convenciones
- Carpetas y archivos en minúscula, sin espacios ni tildes, palabras con guion: `exactitud-precision.png`.
- Excepción: los `.py` usan guion bajo para poder importarlos: `newton_raphson.py`.
- Cada unidad: `diapositivas.tex` + `img/` + `codigo/` + `material/`.
- El código de las diapositivas vive en `codigo/*.py` y se inserta con `\codigo[firstline=..,lastline=..]{ruta}`; así el mismo archivo se ejecuta y se proyecta.
- En las unidades se usa `ColorPrimario` en lugar de `blue`/`red` para que el color siga a la universidad.
- Documento completo de la organización: [docs/organizacion.md](docs/organizacion.md).
- Evaluaciones y soluciones **no** van aquí: este repositorio es público.
- `ColorPrimario`: USTA `#004387` (tomado del escudo oficial), Unillanos RGB 227,6,29 (Pantone 485C, manual MN-COM-02 v03).
- Los colores `blue`/`red` que quedan en las unidades son de series de gráficas, no institucionales.

## Python
```bash
pip install -r requirements.txt
python unidades/U2-raices/codigo/biseccion.py
```

Algunos programas de la unidad 1 piden datos con `input()`. `extra-optimizacion/codigo/estudio_caso.py` es un esquema y no se ejecuta solo.

## Talleres, preparciales y parciales (`evaluaciones/`)
Banco de ejercicios por temática con sorteo aleatorio o selección manual por categoría (básico, intermedio,
avanzado, código, aplicación), para USTA o Unillanos, en versión de enunciado o de solucionario.
Se compila con **pdflatex** (no XeLaTeX). En Overleaf: Main document = `evaluaciones/actividad.tex`,
Compiler = pdfLaTeX; los interruptores están al inicio de ese archivo. En el computador:
```bash
cd evaluaciones
python3 generar.py actividades/taller-U2-metodos-cerrados.tex --universidad USTA --grupos 6
```
Instrucciones completas en `evaluaciones/LEEME.md`.
