
FROM python:3.13-slim

# Prevent Python from writing .pyc files and buffer output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# Install Python dependencies
COPY requirements-docker.txt .

RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements-docker.txt

# Copy application source code
COPY app/ app/
COPY src/ src/

# Create a non-root user for security
RUN useradd --create-home appuser && \
    chown -R appuser:appuser /app

USER appuser

# FastAPI port
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/ready', timeout=3)"

# Start the API
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
