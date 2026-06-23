import os
import time

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
from sentence_transformers import SentenceTransformer
import anthropic

# Base de conocimiento: documentos que el LLM no conoce de antemano
documentos = [
    "El proyecto Orión fue lanzado en 2024 por la empresa Nexus Corp. "
    "Su objetivo es reducir el consumo energético de centros de datos en un 40 %.",

    "La tecnología de enfriamiento líquido de Nexus Corp usa un fluido dieléctrico "
    "patentado llamado CryoFlux, completamente biodegradable.",

    "El proyecto Orión redujo las emisiones de CO₂ de sus primeros clientes "
    "en un promedio de 32 toneladas anuales por rack de servidores.",

    "CryoFlux tiene un punto de ebullición de 58 °C, ideal para servidores "
    "que operan a alta densidad de potencia.",

    "Nexus Corp planea expandir el proyecto Orión a Europa en 2026, "
    "comenzando por Alemania y los Países Bajos.",
]

# 1) Embedding: convertir cada documento en un vector (modelo local, sin API key)
modelo = SentenceTransformer("all-MiniLM-L6-v2")
vectores = modelo.encode(documentos)
dim = vectores.shape[1]
print(f"[1] {len(documentos)} documentos embebidos (dim={dim})")

# 2) Indexar la base de conocimiento en Qdrant
client = QdrantClient(host=os.getenv("QDRANT_HOST", "localhost"), port=6333)
for _ in range(10):
    try:
        client.get_collections()
        break
    except Exception:
        time.sleep(1)

if client.collection_exists("rag_demo"):
    client.delete_collection("rag_demo")
client.create_collection(
    "rag_demo",
    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
)
client.upsert(
    "rag_demo",
    points=[
        PointStruct(id=i, vector=v.tolist(), payload={"texto": documentos[i]})
        for i, v in enumerate(vectores)
    ],
)
print("[2] Base de conocimiento indexada en Qdrant ✅")

# 3) Pregunta del usuario
pregunta = "¿Cuál es el impacto ambiental del proyecto Orión y qué tecnología usa?"
print(f"\n[3] Pregunta: {pregunta}")

# 4) Retrieval: buscar los fragmentos más relevantes por similitud semántica
vec_pregunta = modelo.encode(pregunta).tolist()
hits = client.query_points("rag_demo", query=vec_pregunta, limit=3).points
contexto = "\n".join(f"- {h.payload['texto']}" for h in hits)
print(f"\n[4] Fragmentos recuperados (top 3):\n{contexto}")

# 5) Generation: Claude genera la respuesta usando solo el contexto recuperado
llm = anthropic.Anthropic()
prompt = (
    "Usa SOLO la información del contexto para responder la pregunta. "
    "Si la respuesta no está en el contexto, indícalo explícitamente.\n\n"
    f"Contexto:\n{contexto}\n\n"
    f"Pregunta: {pregunta}"
)

print("\n[5] Respuesta generada por Claude:")
with llm.messages.stream(
    model="claude-opus-4-8",
    max_tokens=512,
    messages=[{"role": "user", "content": prompt}],
) as stream:
    for texto in stream.text_stream:
        print(texto, end="", flush=True)
print()
