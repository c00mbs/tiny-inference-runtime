FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src/ src/
COPY eval/ eval/
COPY config.example.json ./
RUN pip install --no-cache-dir .
ENTRYPOINT ["python", "-m", "tiny_inference"]
