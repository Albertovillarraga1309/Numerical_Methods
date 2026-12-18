# -*- coding: utf-8 -*-
"""Rúbricas combinadas del proyecto integrador (formato de rúbricas USTA del docente +
criterios propios de Métodos Numéricos). Fuente única para el LaTeX y los docx.

Cada rúbrica suma 50 puntos. Niveles por criterio de w puntos:
Excelente w, Satisfactorio 0,8w, Aceptable 0,6w, Insuficiente 0,4w,
Deficiente (no presenta) 0,2w en USTA y 0 en Unillanos. Nota = puntos / 10.
Los textos de "extra" se agregan al descriptor Excelente solo si alguna opción
del programa tiene la marca (ia, gemelo, exigente).
"""

PUNTUALIDAD = ("Puntualidad", 5,
    "Entrega en la fecha y hora establecidas.",
    "Entrega en la fecha establecida, pero después de la hora indicada.",
    "Entrega al día siguiente de la fecha establecida.",
    "Entrega dos días después de la fecha establecida.", {})

RUBRICAS = [
 dict(titulo="Rúbrica del entregable 1 (semana 6): formulación y viabilidad", nivel=1, criterios=[
  ("Título", 5,
   "Reúne de forma coherente el problema, el método numérico y la aplicación, y es pertinente con los objetivos.",
   "Reúne el problema y la aplicación, pero no deja ver el método numérico.",
   "Se relaciona con el proyecto, pero es genérico o impreciso.",
   "Tiene poca o ninguna coherencia con el problema y los objetivos.", {}),
  ("Planteamiento del problema y pregunta", 10,
   "Identifica claramente el problema, lo delimita en su contexto y plantea una pregunta verificable, coherente con los objetivos.",
   "El problema está identificado y es coherente; la pregunta es verificable, pero la delimitación está incompleta.",
   "El problema se entiende, pero está poco delimitado; la pregunta no es verificable o no se relaciona con los objetivos.",
   "El problema es ambiguo, no hay pregunta o no es coherente con los objetivos.", {}),
  ("Objetivos y alcance", 10,
   "Objetivos en infinitivo, concisos, medibles y coherentes con la pregunta, sin confundirse con actividades; alcance explícito (qué incluye y qué no) y realizable en 16 semanas.",
   "Objetivos en infinitivo y coherentes, algo extensos o con alguno poco medible; alcance definido.",
   "Objetivos poco concisos o que se confunden con actividades; alcance definido solo en parte.",
   "Objetivos sin relación clara con la pregunta o alcance no realizable.",
   {"exigente": "alcance acotado a simulación 2D cuando no hay hardware",
    "gemelo": "distingue simulación validada de gemelo digital"}),
  ("Modelo matemático y método numérico", 10,
   "Variables con unidades, ecuaciones y supuestos claros; el método se justifica frente a otras alternativas y se identifica la parte que el grupo programará por su cuenta.",
   "Modelo y método pertinentes, con omisiones menores (unidades, supuestos o justificación).",
   "Modelo incompleto o método mencionado sin justificar.",
   "No hay modelo, o el método no tiene relación con el problema.", {}),
  ("Datos, validación y plan de trabajo", 10,
   "Fuente principal y de respaldo con enlace, licencia y variables; referencia de comparación y error que se reportará; cronograma, roles, recursos y presupuesto viables.",
   "Fuente y validación adecuadas; falta la fuente de respaldo, el presupuesto o algún rol.",
   "Fuente identificada, sin un plan de validación claro o con un plan poco viable.",
   "Sin fuente de datos viable, sin referencia de comparación ni plan.",
   {"ia": "plan de partición entrenamiento/validación/prueba sin fuga de información"}),
  PUNTUALIDAD,
 ]),
 dict(titulo="Rúbrica del entregable 2 (semana 11): desarrollo y resultados preliminares", nivel=1, criterios=[
  ("Introducción", 5,
   "Presenta con precisión el tema, el problema y la idea central, y amplía el panorama al lector.",
   "Presenta brevemente el tema y la idea central.",
   "Presenta el tema y la idea central con inconsistencias.",
   "No se comprende el tema ni la idea central.", {}),
  ("Marco teórico y antecedentes", 5,
   "Presenta los conceptos clave y los métodos numéricos que se usan, de lo general a lo específico, con sus condiciones de aplicación y convergencia, sin extenderse innecesariamente y con fuentes citadas.",
   "Conceptos y métodos claros y ordenados, pero con condiciones de aplicación incompletas o texto innecesario.",
   "Conceptos correctos, sin un orden claro o sin relación con el problema.",
   "Conceptos insuficientes, errados o sin articulación.", {}),
  ("Metodología reproducible", 10,
   "Describe los datos y su preparación, los parámetros, el algoritmo, el criterio de parada y la validación, de modo que otra persona pueda repetir el trabajo; es congruente con el planteamiento.",
   "Descripción clara y congruente, con detalles menores por completar.",
   "Descripción general: faltan parámetros, el criterio de parada o la validación.",
   "Descripción vaga que no permite repetir el trabajo.",
   {"ia": "particiones sin fuga (división temporal en series; normalización ajustada solo con entrenamiento)"}),
  ("Implementación propia del método", 15,
   "Método central programado por el grupo, correcto, comentado, ejecutable, con criterio de parada y comparado con la librería de referencia.",
   "Implementación propia funcional, con fallas menores o comparación incompleta.",
   "Implementación propia parcial o con errores que afectan algunos resultados.",
   "Errores graves, o solo se usan funciones de librería.",
   {"ia": "en IA: pérdida, gradiente y descenso de gradiente programados en NumPy y verificados con diferencias finitas"}),
  ("Resultados preliminares y error", 10,
   "Pruebas contra la referencia; error cuantificado (absoluto o relativo, por paso o por iteración) e interpretado, en tablas o gráficas claras.",
   "Comparación con la referencia y error calculado, con interpretación parcial.",
   "Resultados sin cuantificar el error o con gráficas poco claras.",
   "Resultados escasos o sin comparación útil.", {}),
  PUNTUALIDAD,
 ]),
 dict(titulo="Rúbrica del entregable 3 (semana 16): documento final y producto", nivel=1, criterios=[
  ("Resumen, palabras clave y abstract", 5,
   "Resumen de 150 a 200 palabras con problema, objetivo, método, resultados y conclusión; palabras clave suficientes y asociadas al documento; abstract correcto.",
   "Presenta brevemente la idea principal; palabras clave asociadas al documento.",
   "Relacionado con el documento, pero incompleto; palabras clave poco asociadas o sin abstract.",
   "Resumen ambiguo; palabras clave no asociadas al proyecto.", {}),
  ("Implementación propia y reproducibilidad", 10,
   "Implementación propia correcta y comparada con la referencia; el docente la ejecuta con las instrucciones (dependencias y datos de ejemplo) y obtiene las mismas gráficas.",
   "Funcional, con limitaciones documentadas o instrucciones incompletas.",
   "Se ejecuta solo con ayuda o reproduce solo parte de los resultados.",
   "No se ejecuta, es incorrecta o solo usa funciones de librería.",
   {"ia": "en IA: pérdida, gradiente y descenso de gradiente programados en NumPy y verificados"}),
  ("Resultados, validación y análisis", 10,
   "Información relevante, organizada según los objetivos, con gráficas y tablas pertinentes; comparación cuantitativa con la referencia, análisis del error y de la convergencia o la estabilidad, y limitaciones.",
   "Organizada y con comparación cuantitativa, con deficiencias menores en el análisis del error.",
   "Comparación con la referencia sin análisis del error, o con gráficas que no aportan a la comprensión.",
   "Resultados desorganizados, sin validación o con errores graves.", {}),
  ("Producto entregable (software, simulación o prototipo)", 5,
   "Cumple el alcance aprobado en el entregable 1, es acorde con el documento y funciona correctamente.",
   "Cumple el alcance y es acorde con el documento, con fallas menores.",
   "Cumple parcialmente el alcance o presenta fallas de funcionamiento.",
   "Demasiadas fallas, no opera o no cumple el alcance.",
   {"gemelo": "se denomina con precisión (simulación validada o gemelo digital con retroalimentación real)",
    "exigente": "en simulación 2D cumple las restricciones y reporta el error de seguimiento"}),
  ("Conclusiones y recomendaciones", 5,
   "Conclusiones con los hallazgos principales, sustentadas en los resultados; recomendaciones concretas, relacionadas con las conclusiones y que indican su tipo (metodológica, técnica o de datos).",
   "Bien estructuradas, con pequeñas omisiones o problemas de redacción.",
   "Escuetas, poco asociadas a los resultados o que solo repiten los resultados.",
   "Generales, sin relación clara con los resultados.", {}),
  ("Referencias", 5,
   "APA 7 o IEEE aplicado correctamente en el texto y en la lista en todo el documento; fuentes verificables, incluidas fuentes en segunda lengua.",
   "Formato aplicado correctamente en el 70 % al 99 % de las citas.",
   "Formato aplicado correctamente en el 50 % al 69 % de las citas.",
   "Formato aplicado correctamente en menos del 50 % de las citas.", {}),
  ("Redacción, estilo y formato", 5,
   "Redacción fluida, clara y concisa, sin errores de ortografía; transiciones claras entre secciones; ecuaciones, figuras y tablas numeradas y citadas en el texto.",
   "Redacción clara en la mayor parte del documento, con algunos errores.",
   "Redacción clara solo en algunas partes, con varios errores.",
   "Redacción confusa y errores frecuentes que dificultan entender el trabajo.", {}),
  PUNTUALIDAD,
 ]),
 dict(titulo="Rúbrica de la sustentación (entregable 3, individual)", nivel=2, criterios=[
  ("Conocimiento del tema y del método", 15,
   "Demuestra dominio del problema y del método numérico (fundamento, criterio de parada, convergencia y limitaciones) y responde con precisión.",
   "Demuestra conocimiento del problema y del método; responde la mayoría de las preguntas.",
   "Conocimientos generales, con dificultad para responder sobre el método.",
   "No demuestra conocimiento del tema ni del método.", {}),
  ("Explicación del código y de los resultados", 15,
   "Explica cualquier parte del código y relaciona los resultados y el error con el método.",
   "Explica su parte y la mayor parte del proyecto.",
   "Explica con dificultad; quedan dudas sobre el código.",
   "Explica solo algunas partes y quedan dudas significativas.", {}),
  ("Uso del lenguaje y actitud", 5,
   "Lenguaje claro y fluido; capta la atención, muestra convicción y atiende las preguntas y comentarios.",
   "Lenguaje claro y fluido; muestra interés en las preguntas.",
   "Lenguaje claro en la mayoría de las ocasiones; poco interés en los aportes.",
   "Lenguaje confuso; no atiende sugerencias ni preguntas.", {}),
  ("Organización y manejo del tiempo", 5,
   "Buen manejo del tiempo, con participación equilibrada de los integrantes.",
   "Buen manejo del tiempo, con participación desigual de los integrantes.",
   "Manejo del tiempo deficiente; la presentación recae en uno o dos integrantes.",
   "Mucho tiempo en secciones poco relevantes; se aprecia que el trabajo lo hizo una sola persona.", {}),
  ("Material de apoyo y demostración", 10,
   "Diapositivas claras, con el texto necesario, figuras pertinentes y demostración en vivo del producto.",
   "Material adecuado, pero le falta información relevante o la demostración es parcial.",
   "Material escueto o poco pertinente; sin demostración.",
   "Material incompleto o desorganizado.", {}),
 ]),
]

EXTRAS_TEX = {"ia": "hayIA", "gemelo": "hayGemelo", "exigente": "hayExigente"}
# Formato IEEE (booleano formatoIEEE, lo activa programas/electronica/programa.tex).
IEEE_REFERENCIAS_TEX = r"\ifbool{formatoIEEE}{Estilo IEEE (citas numeradas entre corchetes)}{APA 7 o IEEE}"
IEEE_FORMATO_TEX = r"\ifbool{formatoIEEE}{; documento en la plantilla oficial IEEE de artículo de conferencia, sin alterar su formato}{}"

# Avances 1 y 2 de Electrónica (Unillanos): criterio extra de 5 pts por la plantilla IEEE.
# Para seguir en 50 pts, el criterio indicado en IEEE_AJUSTE baja 5 pts (solo con formatoIEEE).
IEEE_CRITERIO = ("Plantilla IEEE y referencias", 5,
    "Documento en la plantilla oficial IEEE de artículo de conferencia, sin alterar su formato; ecuaciones, figuras y tablas numeradas; referencias en estilo IEEE, citadas en el texto y verificables.",
    "Usa la plantilla con alteraciones menores o con algunos errores en el estilo IEEE de las citas.",
    "Usa la plantilla solo en parte o con alteraciones notables; estilo IEEE en pocas citas.",
    "No usa la plantilla IEEE o las referencias no siguen el estilo IEEE.", {})
IEEE_AJUSTE = {"entregable 1 ": "Objetivos y alcance",
               "entregable 2 ": "Resultados preliminares y error"}


def ajuste_ieee(titulo):
    """Criterio que cede 5 pts al de la plantilla IEEE en esta rúbrica, o None."""
    for clave, crit in IEEE_AJUSTE.items():
        if clave in titulo:
            return crit
    return None


def rubricas_ieee():
    """Rúbricas para un programa con formato IEEE (para las guías .docx)."""
    out = []
    for r in RUBRICAS:
        crit = ajuste_ieee(r["titulo"])
        if crit is None:
            out.append(r)
            continue
        cs = [(c[0], c[1] - 5) + tuple(c[2:]) if c[0] == crit else c for c in r["criterios"]]
        cs.insert(len(cs) - 1, IEEE_CRITERIO)  # antes de Puntualidad
        assert sum(c[1] for c in cs) == 50
        out.append(dict(r, criterios=cs))
    return out


def puntos(w):
    return [w, w * 4 // 5, w * 3 // 5, w * 2 // 5]


def tex_escape(s):
    return s.replace("%", r"\,\%")


def emitir_tex(ruta):
    L = ["% ==================================================================",
         "%  Rúbricas del proyecto integrador. GENERADO con rubricas_data.py",
         "%  (fuente común con las guías .docx). Formato de rúbrica del docente:",
         "%  5 niveles, 50 puntos por rúbrica, nota = puntos/10. El nivel Deficiente",
         "%  vale \\ptsDef{w}: w/5 en USTA (nota mínima 1,0) y 0 en Unillanos.",
         "% =================================================================="]
    for r in RUBRICAS:
        tot = sum(c[1] for c in r["criterios"])
        assert tot == 50, (r["titulo"], tot)
        L.append(f"\\begin{{rubrica}}{{{r['titulo']}}}{{{r['nivel']}}}")
        cede = ajuste_ieee(r["titulo"])
        for nombre, w, ex, sa, ac, ins, extra in r["criterios"]:
            if cede and nombre == "Puntualidad":
                n, wi, a1, a2, a3, a4, _ = IEEE_CRITERIO
                L.append(f"\\ifbool{{formatoIEEE}}{{\\crit{{{n}}}{{{wi}}}\n  {{{a1}}}\n  {{{a2}}}\n  {{{a3}}}\n  {{{a4}}}}}{{}}")
            exs = tex_escape(ex)
            for k, v in extra.items():
                exs = exs.rstrip(".") + f"\\ifbool{{{EXTRAS_TEX[k]}}}{{; {tex_escape(v)}}}{{}}"
            # Solo LaTeX: Electrónica (Unillanos) exige IEEE; USTA conserva «APA 7 o IEEE».
            if nombre == "Referencias":
                exs = exs.replace("APA 7 o IEEE", IEEE_REFERENCIAS_TEX)
            if nombre == "Redacción, estilo y formato" and "entregable 3" in r["titulo"] and r["nivel"] == 1:
                exs = exs.rstrip(".") + IEEE_FORMATO_TEX
            if not exs.endswith("."):
                exs += "."
            wt = f"\\ifbool{{formatoIEEE}}{{{w - 5}}}{{{w}}}" if cede == nombre else w
            L.append(f"\\crit{{{nombre}}}{{{wt}}}\n  {{{exs}}}\n  {{{tex_escape(sa)}}}\n  {{{tex_escape(ac)}}}\n  {{{tex_escape(ins)}}}")
        L.append("\\end{rubrica}\n")
    open(ruta, "w").write("\n".join(L))


if __name__ == "__main__":
    import sys
    emitir_tex(sys.argv[1])
