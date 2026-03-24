FROM python:3.11-slim

# System dependencies for catboost and matplotlib
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    git \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN curl -Ls https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.cargo/bin:$PATH"

WORKDIR /workspace

# Copy dependency files first for layer caching
COPY pyproject.toml uv.lock ./

# Install all dependencies (uses locked versions for exact reproducibility)
RUN uv sync --frozen

# Copy source
COPY . .

# Smoke-test imports on build
RUN uv run python -c "from src.datasets import DATASET_REGISTRY; from src.models import MODEL_REGISTRY; print('OK')"

# Default: run the quick synthetic benchmark
CMD ["uv", "run", "python", "src/run_comparison.py", \
     "--dataset", "nie_wager_B", "--n_reps", "10", "--n_jobs", "2"]
