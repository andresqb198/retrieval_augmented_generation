# Demo: RAG (Retrieval-Augmented Generation)

Demo mínima para explicar en **menos de 5 minutos** cómo funciona **RAG**,
la técnica que permite a un LLM responder preguntas sobre información privada
o reciente que no estaba en su entrenamiento.

## El problema que RAG resuelve

Los LLMs tienen un conocimiento fijo (el corpus de entrenamiento). Si le preguntas
a Claude sobre la política interna de tu empresa, un proyecto confidencial, o
eventos después de su fecha de corte, no puede responder bien.

RAG lo soluciona en tres fases:

1. **Indexing** — Los documentos propios se convierten en embeddings y se
   almacenan en una base vectorial (Qdrant).
2. **Retrieval** — La pregunta del usuario se embebe y se usa para encontrar
   los fragmentos más relevantes por similitud semántica.
3. **Generation** — El LLM recibe la pregunta *más* esos fragmentos como
   contexto y genera una respuesta fundamentada en ellos.

## Cómo correr

```bash
export ANTHROPIC_API_KEY=sk-ant-...
docker compose up --build
```

> El primer `--build` descarga `torch` y el modelo `all-MiniLM-L6-v2`. Las
> siguientes ejecuciones son rápidas gracias a la caché de Docker.

## Qué mirar

El log del contenedor `app` imprime los 5 pasos del pipeline:

```
[1] 5 documentos embebidos (dim=384)
[2] Base de conocimiento indexada en Qdrant ✅

[3] Pregunta: ¿Cuál es el impacto ambiental del proyecto Orión y qué tecnología usa?

[4] Fragmentos recuperados (top 3):
- El proyecto Orión redujo las emisiones de CO₂ ...
- La tecnología de enfriamiento líquido de Nexus Corp usa CryoFlux ...
- CryoFlux tiene un punto de ebullición de 58 °C ...

[5] Respuesta generada por Claude:
El proyecto Orión de Nexus Corp ha tenido un impacto ambiental significativo...
```

El dashboard de Qdrant: http://localhost:6333/dashboard → colección `rag_demo`.

Para limpiar:

```bash
docker compose down
```

## Los 5 pasos (`demo.py`)

1. **Embedding de documentos** — `all-MiniLM-L6-v2` convierte la base de
   conocimiento en vectores (local, sin API key).
2. **Indexing en Qdrant** — Los vectores se insertan con el texto original
   como metadato (payload).
3. **Pregunta del usuario** — La pregunta de ejemplo que se va a responder.
4. **Retrieval** — La pregunta se embebe y Qdrant devuelve los 3 fragmentos
   más similares semánticamente.
5. **Generation** — Claude recibe el contexto recuperado y genera la respuesta
   usando *solo* esa información.

## Stack

- **Qdrant** — base de datos vectorial (vía Docker).
- **sentence-transformers** (`all-MiniLM-L6-v2`) — embeddings locales, sin API key.
- **Anthropic Claude** (`claude-opus-4-8`) — generación de la respuesta final.
- **Python** + **Docker Compose**.
