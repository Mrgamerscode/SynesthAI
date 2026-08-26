#!/usr/bin/env bash
# first_run.sh  —  complete first-time setup
# Run from the repo root after cloning.

set -e

echo "=== SynesthAI v9 First-Run Setup ==="
echo ""

# 1. Create .env if it doesn't exist
if [ ! -f .env ]; then
  echo "Creating .env from template..."
  cat > .env << 'ENVEOF'
# SynesthAI environment
# No API keys needed — everything runs locally.
ENVEOF
  echo ".env created (no keys required)."
fi

# 2. Start Ollama first so we can pull the model
echo ""
echo "Starting Ollama service..."
docker compose up -d ollama
sleep 5

# 3. Pull the LLM model
echo ""
echo "Pulling LLM model (llama3.2, ~2GB, one-time download)..."
bash scripts/pull_models.sh

# 4. Build + start everything
echo ""
echo "Building and starting all services..."
docker compose up -d --build

echo ""
echo "=== Setup complete! ==="
echo "App: http://localhost:8000"
echo "Ollama: http://localhost:11434"
echo "MinIO: http://localhost:9001  (synesthai / synesthai123)"
