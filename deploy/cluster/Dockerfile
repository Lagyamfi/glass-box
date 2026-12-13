# The Glass Box engine as a plain HTTP server, for any GPU host (Kaskazi Endpoints, a cloud VM, a laptop).
# Build from the repository root:  docker build -f deploy/cluster/Dockerfile -t glass-box-engine .
FROM pytorch/pytorch:2.9.1-cuda12.8-cudnn9-runtime

WORKDIR /app
COPY pipeline /app/pipeline
RUN pip install --no-cache-dir "/app/pipeline[ml,serve]"

ENV GLASSBOX_MODEL=Qwen/Qwen3-4B \
    GLASSBOX_DTYPE=bf16 \
    HF_HOME=/models \
    PORT=8000
EXPOSE 8000

# Optional: GLASSBOX_API_TOKEN (require a bearer token), GLASSBOX_CORS_ORIGINS (comma-separated).
CMD ["sh", "-c", "uvicorn glassbox.serve.http:app --host 0.0.0.0 --port ${PORT}"]
