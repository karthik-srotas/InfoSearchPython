FROM python:3.11-slim

# Set working directory
WORKDIR /app

# Install system deps for some python packages (if needed)
RUN apt-get update \
    && apt-get install -y --no-install-recommends build-essential git \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install
COPY requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# Copy application source
COPY . /app

# Port used by any ASGI server or wrapper; keep configurable via env
ENV PORT=8080
EXPOSE 8080

# Default: run the FastAPI server
CMD ["python", "smart_search_api.py"]
