# callctl in a container: `docker run -v "$PWD:/work" --env-file .env callctl agents list`
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.9 /uv /usr/local/bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never

WORKDIR /app
# Dependencies first, so code changes do not reinstall them.
COPY pyproject.toml uv.lock README.md LICENSE ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev

# Run as a normal user. Agents, campaigns and the call database live in /work.
RUN useradd --create-home --uid 10001 callctl && mkdir /work && chown callctl /work
USER callctl
WORKDIR /work
ENV PATH=/app/.venv/bin:$PATH
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=3s CMD python -c \
  "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health')" || exit 1
ENTRYPOINT ["callctl"]
CMD ["--help"]
