---
title: Hinglish ToolBench
emoji: 🛺
colorFrom: yellow
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Hinglish requests to validated tool calls, on CPU
---

# Hinglish ToolBench: live demo

Type a request the way people text in India (Hinglish, Hindi in Devanagari, or Indian English).
A fine-tuned Qwen3 model running on this Space's CPU (llama.cpp, GGUF) turns it into calls to
17 app tools. Each call is checked against the tool schema, and only valid calls run, against a mock
backend. No real money, tickets or food are involved.

- **Code, data pipeline, benchmark and results:** <https://github.com/Rehan2424/hinglish-toolbench>
- **Endpoints:** `POST /api/chat`, `GET /api/tools`, `GET /api/stats`, `GET /metrics`
  (Prometheus), `GET /health`, interactive API docs at `/docs`.
- **Privacy:** the service keeps only counts and timings, never the text you type.

This Space is built from `deploy/` in the repository by `scripts/deploy_space.py`.
