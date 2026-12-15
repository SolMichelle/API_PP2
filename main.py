import re
import unicodedata
from fastapi import FastAPI, HTTPException
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel
from pathlib import Path

# Inicializar la aplicación FastAPI
app = FastAPI(
    title="API de contenido audiovisual",
    description="MVP para consultar métricas del catálogo unificado, valoraciones y recomendaciones.",
    version="1.0.0"
)

# ---------------------------------------------------------
# 1. Carga única de datos al iniciar la API
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
RUTA_CATALOGO = BASE_DIR / "datos" / "catalogo_unificado.csv"
catalogo = pd.read_csv(RUTA_CATALOGO)


def normalizar_texto(texto: str) -> str:
    """Pasa a minúsculas, quita tildes y elimina espacios en los extremos."""
    if not isinstance(texto, str):
        return ""
    texto = texto.strip().lower()
    texto_sin_tildes = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in texto_sin_tildes if not unicodedata.combining(c))


def limpiar_titulo_flexible(texto: str) -> str:
    """Normaliza tildes, minúsculas y puntuación básica para comparar títulos."""
    base = normalizar_texto(texto)
    limpio = re.sub(r"[^a-z0-9\s]", " ", base)
    return re.sub(r"\s+", " ", limpio).strip()


# Prepara columnas auxiliares normalizadas una sola vez al arrancar
catalogo["title_norm"] = catalogo["title"].apply(normalizar_texto)
catalogo["title_flex"] = catalogo["title"].apply(limpiar_titulo_flexible)
catalogo["mes_norm"] = catalogo["mes_incorporacion"].apply(normalizar_texto)
catalogo["dia_norm"] = catalogo["dia_semana_incorporacion"].apply(normalizar_texto)


def contiene_persona_exacta(valor_campo, persona_norm: str) -> bool:
    """Devuelve True si persona_norm coincide con algún elemento separado por coma."""
    if pd.isna(valor_campo) or not str(valor_campo).strip():
        return False
    elementos = [normalizar_texto(item) for item in str(valor_campo).split(",")]
    return persona_norm in elementos


def formatear_generos(valor_generos):
    """Devuelve una lista limpia de géneros o None si no hay dato."""
    if pd.isna(valor_generos) or not str(valor_generos).strip():
        return None
    return [g.strip() for g in str(valor_generos).split(",") if g.strip()]


def buscar_coincidencias_titulo(df: pd.DataFrame, consulta: str, max_flexibles: int = 10):
    """
    1) Busca coincidencia exacta normalizada.
    2) Si no hay, busca coincidencia flexible por frase o palabras clave.
    """
    consulta_exacta = normalizar_texto(consulta)
    consulta_flex = limpiar_titulo_flexible(consulta)

    if not consulta_flex:
        return df.iloc[0:0], "ninguna"

    # Nivel 1: coincidencia exacta normalizada
    exactas = df[df["title_norm"] == consulta_exacta]
    if not exactas.empty:
        return exactas, "exacta"

    # Nivel 2: coincidencia flexible
    mask_frase = df["title_flex"].str.contains(re.escape(consulta_flex), regex=True, na=False)

    palabras = consulta_flex.split()
    mask_palabras = pd.Series(True, index=df.index)
    for palabra in palabras:
        mask_palabras = mask_palabras & df["title_flex"].str.contains(
            rf"(?:^|\s){re.escape(palabra)}(?:\s|$)", regex=True, na=False
        )

    candidatas = df[mask_frase | mask_palabras].copy()
    if candidatas.empty:
        return candidatas, "ninguna"

    starts = candidatas["title_flex"].str.startswith(consulta_flex, na=False)
    has_phrase = mask_frase.loc[candidatas.index]

    candidatas["_prioridad"] = np.where(starts, 0, np.where(has_phrase, 1, 2))
    candidatas = candidatas.sort_values(["_prioridad", "title"]).drop(columns=["_prioridad"])

    return candidatas.head(max_flexibles), "flexible"


# ---------------------------------------------------------
# 2. Ruta raíz para verificar que la API está viva
# ---------------------------------------------------------
@app.get("/")
def inicio():
    return {"mensaje": "API en funcionamiento. Visitá /docs para probar los endpoints."}


# ---------------------------------------------------------
# 3. Endpoint: cantidad_filmaciones_mes
# ---------------------------------------------------------
@app.get("/cantidad_filmaciones_mes/{mes}")
def cantidad_filmaciones_mes(mes: str):
    mes_limpio = normalizar_texto(mes)
    meses_validos = {
        "enero", "febrero", "marzo", "abril", "mayo", "junio",
        "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"
    }
    if mes_limpio not in meses_validos:
        raise HTTPException(
            status_code=404,
            detail=f"Mes inválido: '{mes}'. Ingresá un mes de enero a diciembre."
        )

    cantidad = int((catalogo["mes_norm"] == mes_limpio).sum())
    return {
        "mensaje": f"{cantidad} cantidad de títulos fueron incorporados al catálogo en el mes de {mes_limpio}",
        "mes": mes_limpio,
        "cantidad": cantidad
    }


# ---------------------------------------------------------
# 4. Endpoint: cantidad_filmaciones_dia
# ---------------------------------------------------------
@app.get("/cantidad_filmaciones_dia/{dia}")
def cantidad_filmaciones_dia(dia: str):
    dia_limpio = normalizar_texto(dia)
    dias_validos = {
        "lunes", "martes", "miercoles", "jueves", "viernes", "sabado", "domingo"
    }
    if dia_limpio not in dias_validos:
        raise HTTPException(
            status_code=404,
            detail=f"Día inválido: '{dia}'. Ingresá un día de lunes a domingo, sin acentos ni caracteres especiales."
        )

    cantidad = int((catalogo["dia_norm"] == dia_limpio).sum())
    return {
        "mensaje": f"{cantidad} cantidad de títulos fueron incorporados al catálogo en los días {dia_limpio}",
        "dia": dia_limpio,
        "cantidad": cantidad
    }


# ---------------------------------------------------------
# 5. Endpoint: score_titulo
# ---------------------------------------------------------
@app.get("/score_titulo/{titulo}")
def score_titulo(titulo: str):
    coincidencias, tipo_busqueda = buscar_coincidencias_titulo(catalogo, titulo)

    if coincidencias.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró el título '{titulo}'."
        )

    resultados = []
    for _, fila in coincidencias.iterrows():
        score = None if pd.isna(fila["score_promedio"]) else round(float(fila["score_promedio"]), 2)
        anio = int(fila["release_year"])
        plat = fila["plataforma"]
        nombre_real = fila["title"]
        generos = formatear_generos(fila.get("listed_in"))

        resultados.append({
            "mensaje": f"El título {nombre_real} ({plat}) fue estrenado en el año {anio} con un score promedio de {score}",
            "titulo": nombre_real,
            "plataforma": plat,
            "generos": generos,
            "anio_estreno": anio,
            "score": score
        })

    if len(resultados) == 1:
        resultados[0]["tipo_coincidencia"] = tipo_busqueda
        return resultados[0]

    return {
        "mensaje": f"Se encontraron {len(resultados)} coincidencias para '{titulo}'.",
        "tipo_coincidencia": tipo_busqueda,
        "coincidencias": resultados
    }


# ---------------------------------------------------------
# 6. Endpoint: votos_titulo
# ---------------------------------------------------------
UMBRAL_VOTOS = 100


@app.get("/votos_titulo/{titulo}")
def votos_titulo(titulo: str):
    coincidencias, tipo_busqueda = buscar_coincidencias_titulo(catalogo, titulo)

    if coincidencias.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró el título '{titulo}'."
        )

    resultados = []
    for _, fila in coincidencias.iterrows():
        votos = int(fila["cantidad_valoraciones"])
        anio = int(fila["release_year"])
        plat = fila["plataforma"]
        nombre_real = fila["title"]
        generos = formatear_generos(fila.get("listed_in"))

        if votos < UMBRAL_VOTOS:
            resultados.append({
                "mensaje": f"El título {nombre_real} ({plat}) no cumple con el mínimo de {UMBRAL_VOTOS} valoraciones requeridas."
            })
        else:
            promedio = round(float(fila["score_promedio"]), 2)
            resultados.append({
                "mensaje": f"El título {nombre_real} fue estrenado en el año {anio}. El mismo cuenta con un total de {votos} valoraciones, con un promedio de {promedio}",
                "titulo": nombre_real,
                "plataforma": plat,
                "generos": generos,
                "anio_estreno": anio,
                "cantidad_valoraciones": votos,
                "promedio": promedio
            })

    if len(resultados) == 1:
        resultados[0]["tipo_coincidencia"] = tipo_busqueda
        return resultados[0]

    return {
        "mensaje": f"Se encontraron {len(resultados)} coincidencias para '{titulo}'.",
        "tipo_coincidencia": tipo_busqueda,
        "coincidencias": resultados
    }


# ---------------------------------------------------------
# 7. Endpoint: get_actor
# ---------------------------------------------------------
@app.get("/get_actor/{nombre_actor}")
def get_actor(nombre_actor: str):
    actor_limpio = normalizar_texto(nombre_actor)
    if not actor_limpio:
        raise HTTPException(status_code=404, detail="Debe ingresar un nombre de actor válido.")

    participaciones = catalogo[catalogo["cast"].apply(lambda x: contiene_persona_exacta(x, actor_limpio))]

    if participaciones.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No se encontraron participaciones como actor para '{nombre_actor}' (nota: plataformas como Hulu casi no registran elenco)."
        )

    cantidad_titulos = int(len(participaciones))
    scores_validos = participaciones["score_promedio"].dropna()
    score_promedio_actor = round(float(scores_validos.mean()), 2) if not scores_validos.empty else None

    return {
        "mensaje": f"El actor {nombre_actor.strip()} ha participado en {cantidad_titulos} títulos, con un score promedio de {score_promedio_actor} por título",
        "actor": nombre_actor.strip(),
        "cantidad_titulos": cantidad_titulos,
        "score_promedio": score_promedio_actor
    }


# ---------------------------------------------------------
# 8. Endpoint: get_director
# ---------------------------------------------------------
@app.get("/get_director/{nombre_director}")
def get_director(nombre_director: str):
    director_limpio = normalizar_texto(nombre_director)
    if not director_limpio:
        raise HTTPException(status_code=404, detail="Debe ingresar un nombre de director válido.")

    dirigidos = catalogo[catalogo["director"].apply(lambda x: contiene_persona_exacta(x, director_limpio))]

    if dirigidos.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No se encontraron títulos dirigidos por '{nombre_director}'."
        )

    cantidad_titulos = int(len(dirigidos))
    scores_validos = dirigidos["score_promedio"].dropna()
    score_promedio_dir = round(float(scores_validos.mean()), 2) if not scores_validos.empty else None

    titulos_detalle = []
    for _, fila in dirigidos.iterrows():
        duracion_texto = fila["duration"] if "duration" in fila and pd.notna(fila["duration"]) else None
        if duracion_texto is None and "duration_int" in fila and pd.notna(fila["duration_int"]):
            unidad = fila["duration_type"] if "duration_type" in fila and pd.notna(fila["duration_type"]) else ""
            duracion_texto = f"{fila['duration_int']} {unidad}".strip()

        titulos_detalle.append({
            "titulo": fila["title"],
            "plataforma": fila["plataforma"],
            "generos": formatear_generos(fila.get("listed_in")),
            "anio_estreno": int(fila["release_year"]),
            "tipo": fila["type"],
            "duracion": duracion_texto,
            "score": None if pd.isna(fila["score_promedio"]) else round(float(fila["score_promedio"]), 2)
        })

    return {
        "mensaje": f"El director {nombre_director.strip()} ha dirigido {cantidad_titulos} títulos, con un score promedio de {score_promedio_dir}",
        "director": nombre_director.strip(),
        "cantidad_titulos": cantidad_titulos,
        "score_promedio": score_promedio_dir,
        "titulos": titulos_detalle
    }


# ---------------------------------------------------------
# 9. Sistema de recomendación (TF-IDF ponderado + coseno)
# ---------------------------------------------------------
catalogo_rec = catalogo.reset_index(drop=True)

generos_txt = catalogo_rec["listed_in"].fillna("").astype(str)
tipo_txt = catalogo_rec["type"].fillna("").astype(str)
desc_txt = catalogo_rec["description"].fillna("").astype(str)

texto_contenido = (generos_txt + " ") * 2 + (tipo_txt + " ") + desc_txt

vectorizador_tfidf = TfidfVectorizer(
    stop_words="english",
    ngram_range=(1, 2),
    min_df=2
)
matriz_tfidf = vectorizador_tfidf.fit_transform(texto_contenido)


@app.get("/recomendacion/{titulo}")
def recomendacion(titulo: str):
    coincidencias, tipo_busqueda = buscar_coincidencias_titulo(catalogo_rec, titulo, max_flexibles=5)

    if coincidencias.empty:
        raise HTTPException(
            status_code=404,
            detail=f"No se encontró el título '{titulo}' para generar recomendaciones."
        )

    idx_consulta = int(coincidencias.index[0])
    fila_consulta = catalogo_rec.iloc[idx_consulta]
    titulo_consulta_norm = normalizar_texto(fila_consulta["title"])

    similitudes = linear_kernel(matriz_tfidf[idx_consulta], matriz_tfidf).flatten()
    indices_ordenados = similitudes.argsort()[::-1]

    nombres_recomendados = []
    detalle_recomendaciones = []
    vistos_norm = {titulo_consulta_norm}

    for i in indices_ordenados:
        idx_cand = int(i)
        if idx_cand == idx_consulta:
            continue
        fila_cand = catalogo_rec.iloc[idx_cand]
        nombre_cand = fila_cand["title"]
        nombre_cand_norm = normalizar_texto(nombre_cand)

        if nombre_cand_norm in vistos_norm:
            continue

        vistos_norm.add(nombre_cand_norm)
        nombres_recomendados.append(nombre_cand)
        detalle_recomendaciones.append({
            "titulo": nombre_cand,
            "plataforma": fila_cand["plataforma"],
            "generos": formatear_generos(fila_cand.get("listed_in")),
            "similitud": round(float(similitudes[idx_cand]), 3)
        })

        if len(nombres_recomendados) == 5:
            break

    return {
        "mensaje": f"Top 5 títulos similares a '{fila_consulta['title']}'.",
        "tipo_coincidencia": tipo_busqueda,
        "titulo_consultado": fila_consulta["title"],
        "plataforma_consultada": fila_consulta["plataforma"],
        "generos_consultados": formatear_generos(fila_consulta.get("listed_in")),
        "recomendaciones": nombres_recomendados,
        "detalle_recomendaciones": detalle_recomendaciones
    }

