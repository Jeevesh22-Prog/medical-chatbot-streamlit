#!/usr/bin/env bash
cd "$(dirname "$0")"
. .venv/bin/activate
echo "API docs: http://localhost:8000/docs"
uvicorn api:app --port 8000
