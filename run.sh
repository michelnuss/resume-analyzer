#!/bin/bash
set -e

# Colors for output
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$PROJECT_DIR"

# Load .env if it exists
if [ -f .env ]; then
  set -a
  source .env
  set +a
  echo -e "${GREEN}✓ Loaded .env${NC}"
fi

# Check for required API configuration (either direct Anthropic or Azure)
if [ -z "$AZURE_ENDPOINT" ] && [ -z "$ANTHROPIC_API_KEY" ]; then
  echo -e "${RED}ERROR: No API configuration found. Copy .env.example to .env and fill in either:${NC}"
  echo -e "${RED}  - AZURE_ENDPOINT + AZURE_API_KEY (for Azure-hosted Anthropic)${NC}"
  echo -e "${RED}  - ANTHROPIC_API_KEY (for direct Anthropic API)${NC}"
  exit 1
fi

if [ -n "$AZURE_ENDPOINT" ] && [ -z "$AZURE_API_KEY" ]; then
  echo -e "${RED}ERROR: AZURE_ENDPOINT is set but AZURE_API_KEY is missing.${NC}"
  exit 1
fi

echo -e "${BLUE}Starting Resume Analyzer...${NC}"

# Start backend in background
echo -e "${GREEN}[1/2] Starting backend on port 7071...${NC}"
cd app
poetry run func start > /tmp/backend.log 2>&1 &
BACKEND_PID=$!
cd ..

# Wait for backend to be ready (max 30 seconds)
echo "Waiting for backend to start..."
for i in {1..30}; do
  if curl -s http://localhost:7071/api/health > /dev/null 2>&1; then
    echo -e "${GREEN}✓ Backend is ready${NC}"
    break
  fi
  if [ $i -eq 30 ]; then
    echo -e "${RED}Backend failed to start. Check /tmp/backend.log${NC}"
    kill $BACKEND_PID 2>/dev/null || true
    exit 1
  fi
  sleep 1
done

# Start Streamlit in foreground
echo -e "${GREEN}[2/2] Starting Streamlit on port 8501...${NC}"
poetry run streamlit run streamlit_app.py

# Cleanup on exit
trap "kill $BACKEND_PID 2>/dev/null || true" EXIT
