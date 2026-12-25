# One image for the API and for the one-off database jobs. Models and data are mounted, not baked
# in, so a promotion or rollback needs no new image.
FROM python:3.11-slim AS build
WORKDIR /build
COPY pyproject.toml constraints.txt ./
# dependencies first: this layer is reused until they change
# mlflow-skinny can load and run models; full MLflow adds its server, pyarrow and matplotlib
RUN python -c "import tomllib; print('\n'.join(tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']))" \
        | sed 's/^mlflow/mlflow-skinny/' > requirements.txt \
    && python -m venv /venv \
    && /venv/bin/pip install --no-cache-dir --disable-pip-version-check -r requirements.txt -c constraints.txt \
    # 300 MB that XGBoost only uses with several GPUs
    && /venv/bin/pip uninstall -y nvidia-nccl-cu12

FROM python:3.11-slim
RUN useradd --uid 10001 --no-create-home app
WORKDIR /app
COPY --from=build /venv /venv
COPY . .
ENV PATH=/venv/bin:$PATH \
    PYTHONPATH=/app/src:/app \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HOME=/tmp \
    MPLCONFIGDIR=/tmp \
    MLFLOW_DISABLE_TELEMETRY=true
ARG GIT_COMMIT=unknown
LABEL org.opencontainers.image.source=https://github.com/shubham000000/seoul-bikeops-mlops \
    org.opencontainers.image.revision=$GIT_COMMIT \
    org.opencontainers.image.licenses=MIT
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=60s --retries=3 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health/ready', timeout=4)"]
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
