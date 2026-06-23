FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
# Instala primero torch CPU-only (evita descargar ~1.5 GB de librerías CUDA)
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir -r requirements.txt

# Pre-descarga del modelo para que el contenedor arranque offline y rápido
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

COPY demo.py .

CMD ["python", "demo.py"]
