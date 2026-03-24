FROM python:3.12-slim

# System deps (build tools for some python packages)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
  && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy project files
COPY pyproject.toml /app/pyproject.toml
COPY src /app/src
COPY configs /app/configs
COPY scripts /app/scripts
COPY data /app/data
COPY artifacts /app/artifacts

# Install project (reads dependencies from pyproject.toml)
RUN pip install --no-cache-dir --upgrade pip \
 && pip install --no-cache-dir .

# Default command: run full pipeline (same as you run locally)
CMD ["python", "-m", "capstone_ai.cli.main"]