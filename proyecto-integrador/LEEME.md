# Guía del proyecto integrador (Métodos Numéricos)

Una sola plantilla LaTeX para los tres programas. Lo fijo (reglas, cronograma, entregables,
rúbricas, ficha de inscripción) está en `secciones/`; **cada semestre solo se edita
`programas/<programa>/opciones.tex`** (una `\opcion{...}` por proyecto).

| Programa | Universidad | Escala de las rúbricas |
|---|---|---|
| `electronica` | Unillanos | 0,0 a 5,0 (`escalas/escala-UNILLANOS.tex`) |
| `sistemas` | USTA | 1,0 a 5,0 (`escalas/escala-USTA.tex`) |
| `mecatronica` | USTA | 1,0 a 5,0 (`escalas/escala-USTA.tex`) |

La universidad la fija `programas/<p>/programa.tex`; de ella salen el logo y el color
(`estilos/institucion-<U>.tex`, los mismos de las diapositivas) y la escala.

## Compilar
```bash
./compilar-proyecto.sh                        # los tres programas -> pdf/proyecto-integrador/
./compilar-proyecto.sh "sistemas mecatronica"
```
En Overleaf: Main document = `proyecto-integrador/guia-proyecto.tex`, Compiler = XeLaTeX, y se cambia
`\providecommand{\programa}{sistemas}` en la primera línea útil de ese archivo.

## Campos de una opción
`titulo`, `pregunta`, `problema`, `producto`, `alcance`, `metodos` (con `\metodo{Unidad}{texto}`),
`propio`, `planteamientos` (con `\planteamiento{A}{texto}`), `datos` (claves de `fuentes-datos.tex`,
separadas por comas), `datosextra`, `validacion`, `cupos` (por defecto 2) y las marcas `ia`, `gemelo`,
`exigente`. Las marcas agregan solas los recuadros de la sección 3 y los descriptores de las rúbricas.
La tabla de fuentes de datos solo muestra las fuentes que usan las opciones. Use `\,\%` para el signo %.

## Rúbricas
Formato de rúbrica del docente: cinco niveles (Excelente, Satisfactorio, Aceptable, Insuficiente, Deficiente),
50 puntos por rúbrica y nota = puntos / 10. Cada criterio de w puntos vale w, 0,8w, 0,6w y 0,4w; el nivel
Deficiente (no presenta) vale w/5 en USTA (nota mínima 1,0) y 0 en Unillanos (nota mínima 0,0).
`secciones/rubricas.tex` se **genera** con `python3 proyecto-integrador/rubricas_data.py proyecto-integrador/secciones/rubricas.tex`
(el mismo archivo alimenta las guías .docx); el formato de la tabla está en `secciones/rubricas-formato.tex`.
