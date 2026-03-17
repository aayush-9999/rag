# ============================================================
# RAG System Dockerfile
# Python 3.12 slim base
# ============================================================
FROM python:3.12-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    # Tesseract OCR
    tesseract-ocr \
    tesseract-ocr-eng \
    # Camelot dependencies
    ghostscript \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libglib2.0-0 \
    # PDF dependencies
    poppler-utils \
    # General
    curl \
    git \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first — Docker layer cache
# Only reinstalls if requirements.txt changes
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy project files
COPY . .

# Create data directories
RUN mkdir -p \
    data/uploads \
    data/processed \
    data/indexes \
    logs

# Expose ports
EXPOSE 8000   
EXPOSE 8501   

# Default command — starts both API + frontend
CMD ["python", "main.py"]