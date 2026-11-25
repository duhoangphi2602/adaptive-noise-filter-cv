FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=off

# Install system dependencies for OpenCV and image operations
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    curl \
    git \
    && rm -rf /var/lib/apt/lists/*

# Install uv for ultra-fast Python package management
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

WORKDIR /app

# Copy dependency specifications and package source for editable install
COPY pyproject.toml README.md ./
COPY src/ ./src/

# Install project dependencies
RUN uv pip install --system --break-system-packages -e ".[dev]"

# Copy remaining project files
COPY . .

CMD ["python3", "-m", "noise_filter_cv.pipeline"]
