FROM python:3.11-slim AS build
COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
# Dependencies first, so that a source change keeps this layer.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --frozen --no-dev --no-install-project --extra qdrant --extra ui --extra mcp --extra otel
COPY src ./src
RUN uv sync --frozen --no-dev --no-editable --extra qdrant --extra ui --extra mcp --extra otel

FROM python:3.11-slim
RUN useradd --system --uid 10001 --create-home app && mkdir /data && chown app /data
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" ARXIV_SCALED_DATA_DIR=/data PYTHONUNBUFFERED=1
USER app
WORKDIR /data
VOLUME /data
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s \
  CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"]
ENTRYPOINT ["arxiv-scaled"]
# A public address needs ARXIV_SCALED_API__TOKEN. The server refuses to start without it.
CMD ["serve", "--host", "0.0.0.0"]
