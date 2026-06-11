FROM python:3.11-slim

WORKDIR /app

RUN pip install --no-cache-dir uv

COPY pyproject.toml uv.lock* ./

COPY src/ ./src/

RUN uv sync --frozen --no-dev

COPY docker/config.yaml ./docker/config.yaml

EXPOSE 4000

CMD ["uv", "run", "uvicorn", "src.team5Rag.api.api:app", "--host", "0.0.0.0", "--port", "4000"]