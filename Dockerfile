# The HTTP API with the agents, the interface, and the MCP tool server, which `mari start` runs beside it. See the
# profile "app" in docker-compose.yml. The papers, models and indexes stay in ./data on the computer.
FROM node:22-alpine AS interface
WORKDIR /app/frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY contracts /app/contracts
COPY frontend ./
RUN npm run build

FROM python:3.12-slim
RUN pip install --no-cache-dir uv==0.11.32
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project --no-cache
COPY src ./src
COPY configs ./configs
RUN uv sync --frozen --no-dev --no-cache
COPY --from=interface /app/frontend/dist ./frontend/dist
ENTRYPOINT ["/app/.venv/bin/mari"]
CMD ["start", "--host", "0.0.0.0", "--no-browser"]
