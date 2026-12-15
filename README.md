# API de contenido audiovisual con sistema de recomendación incluido

Proyecto final para **Práctica Profesional 2** orientado a simular un flujo de ingeniería de datos y MLOps sobre catálogos de plataformas de streaming (**Netflix**, **Amazon Prime**, **Hulu** y **Disney+**) y valoraciones de usuarios. Incluye pipeline ETL, análisis exploratorio de datos, una API REST desarrollada con **FastAPI** y un sistema de recomendación basado en contenido.

## Enlace a la API desplegada

* **Documentación interactiva (Swagger UI):** `https://api-pp2.onrender.com/docs`
* **Ruta raíz:** `https://api-pp2.onrender.com`

> *Nota:* En el plan gratuito de Render el servicio puede suspenderse tras períodos de inactividad, por lo que la primera consulta luego de un tiempo sin uso puede demorar unos segundos en responder.

---

## Etapas del proyecto

1. **ETL (`notebooks/01_ETL.ipynb`):** limpieza, normalización de fechas, extracción de duración, creación de identificadores únicos con prefijo de plataforma, corrección de registros con duración desplazada en Hulu, unificación del catálogo y depuración/agregación de valoraciones para generar `datos/catalogo_unificado.csv`.
2. **EDA (`notebooks/02_EDA.ipynb`):** análisis de dimensiones, valores nulos por plataforma, duplicados, composición del catálogo, duración de películas, distribución de valoraciones, análisis crítico de variabilidad vs. azar y nube de palabras.
3. **API y Sistema de recomendación (`main.py` y `notebooks/03_recomendacion.ipynb`):** exposición de los endpoints en FastAPI con normalización de texto, búsqueda exacta y flexible por título, y recomendación por similitud del coseno con TF-IDF optimizada para entornos con memoria acotada.
4. **Repositorio y Deployment:** versionado en GitHub y despliegue como Web Service en Render.

---

## Tecnologías utilizadas

* **Lenguaje y entorno:** Python, entorno virtual (`.venv`), PowerShell / VS Code, Google Colab
* **Procesamiento y análisis de datos:** Pandas, NumPy, Matplotlib, Seaborn, WordCloud
* **Sistema de recomendación:** scikit-learn (`TfidfVectorizer`, `linear_kernel`)
* **API y despliegue:** FastAPI, Uvicorn, Git / GitHub, Render

---

## Estructura del repositorio

```
API_PP2/
├── README.md
├── requirements.txt
├── main.py
├── .gitignore
├── datos/
│   └── catalogo_unificado.csv
└── notebooks/
    ├── 01_ETL.ipynb
    ├── 02_EDA.ipynb
    └── 03_recomendacion.ipynb
```

## Ejecución en local
### Clonar el repositorio:
* git clone [https://github.com/SolMichelle/API_PP2.git](https://github.com/SolMichelle/API_PP2.git)
* cd API_PP2
### Crear y activar un entorno virtual:
* python -m venv .venv
* .\.venv\Scripts\Activate.ps1
### Instalar dependencias:
* .\.venv\Scripts\python.exe -m pip install -r requirements.txt
### Levantar la API:
* .\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
### Probar en el navegador:
* Abrir http://127.0.0.1:8000/docs

## Endpoints y ejemplos de consulta
* GET /cantidad_filmaciones_mes/{mes} — Cantidad de títulos incorporados al catálogo según date_added en el mes indicado.

* GET /cantidad_filmaciones_dia/{dia} — Cantidad de títulos incorporados al catálogo según date_added en el día de la semana indicado.

* GET /score_titulo/{titulo} — Devuelve título, año de estreno, plataforma, géneros y score promedio.

* GET /votos_titulo/{titulo} — Verifica si el título alcanza el umbral mínimo de valoraciones (100) y devuelve cantidad y promedio cuando cumple.

* GET /get_actor/{nombre_actor} — Busca coincidencias exactas en el elenco (cast) y devuelve cantidad de títulos y score promedio.

* GET /get_director/{nombre_director} — Busca coincidencias exactas en dirección (director), calcula el score promedio y detalla los títulos dirigidos.

* GET /recomendacion/{titulo} — Devuelve 5 títulos similares según contenido (TF-IDF + similitud del coseno), excluyendo el título consultado y devolviendo 404 si no se encuentra.

## Decisiones tomadas y limitaciones conocidas
* *Identificadores únicos:* se antepuso un prefijo por plataforma para evitar colisiones de show_id entre catálogos.

* *Corrección en Hulu:* se reubicaron valores de duración que aparecían desplazados en rating cuando duration estaba vacío.

* *Duplicados de valoraciones:* se depuraron valoraciones repetidas por (userId, movieId) conservando la más reciente según timestamp y se cargó en la API únicamente la tabla agregada por título.

* *Umbral en votos_titulo:* se fijó en 100 valoraciones a partir del análisis de distribución y dispersión frente al azar observado en el EDA.

* *Búsqueda de títulos y enriquecimiento de respuestas:* se normalizaron mayúsculas, tildes y puntuación, agregando búsqueda flexible cuando no hay coincidencia exacta, incluyendo plataforma y géneros en las respuestas por título.

* *Optimización de memoria para Render:* se calcula la similitud del coseno únicamente entre el título consultado y el resto sobre la matriz dispersa TF-IDF, evitando la matriz completa para no superar la memoria del plan gratuito.

* *Limitaciones de los datos fuente:* existen valores faltantes importantes en ciertas columnas según la plataforma (por ejemplo, date_added en Amazon Prime o cast/director en Hulu), lo que condiciona consultas específicas sobre esos campos.
