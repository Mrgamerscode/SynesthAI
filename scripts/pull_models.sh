#!/usr/bin/env bash
# pull_models.sh  —  run once after `docker compose up -d ollama`
# Downloads the LLM model into the ollama_data Docker volume.
# No internet access is needed after this step.

set -e

MODEL=${OLLAMA_MODEL:-llama3.2}
CONTAINER=$(docker compose ps -q ollama 2>/dev/null || docker ps -qf name=ollama)

if [ -z "$CONTAINER" ]; then
  echo "ERROR: Ollama container not running. Run: docker compose up -d ollama"
  exit 1
fi

echo ">>> Pulling model: $MODEL"
docker exec "$CONTAINER" ollama pull "$MODEL"

echo ""
echo "Done. Model '$MODEL' is ready."
echo "You can now start all services: docker compose up -d"
