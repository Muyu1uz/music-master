# Agents Platform

Common Agent SDK and Gateway foundation for independently deployed business agents.

## What is included

- `agents_platform_sdk`: protocol models, runtime abstractions, and a FastAPI router for Agent services.
- `agent_gateway`: registry, JWT/RBAC checks, routing, sync invoke, SSE streaming, cancel, run records, and audit records.
- `examples/planner_agent`: sample planner Agent that delegates to `worker-agent` through the Gateway when configured with a token.
- `examples/worker_agent`: sample worker Agent.

Deep Agents and LangGraph are modeled as the default runtime direction. The SDK includes adapters, but the examples use deterministic local logic so the platform can be tested without model credentials.

## Install

Requires Python 3.11 or newer.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]
```

Install runtime extras when you are ready to build model-backed agents:

```powershell
pip install -e .[runtime,dev]
```

## Run

Start infrastructure:

```powershell
docker compose up -d postgres redis
```

Start the services:

```powershell
uvicorn agent_gateway.main:app --host 0.0.0.0 --port 8000
uvicorn examples.worker_agent.main:app --host 0.0.0.0 --port 8011
```

Create a development JWT, then start Planner with that token so it can call Worker through the Gateway:

```powershell
$token = python -c "import jwt; print(jwt.encode({'sub':'u1','tenant_id':'t1','scopes':['agent:invoke','gateway:register']}, 'dev-secret', algorithm='HS256'))"
$env:PLANNER_GATEWAY_TOKEN = $token
uvicorn examples.planner_agent.main:app --host 0.0.0.0 --port 8010
```

You can also create a token separately:

```powershell
python -c "import jwt; print(jwt.encode({'sub':'u1','tenant_id':'t1','scopes':['agent:invoke','gateway:register']}, 'dev-secret', algorithm='HS256'))"
```

Invoke through the Gateway:

```powershell
$token = "<jwt>"
Invoke-RestMethod `
  -Method Post `
  -Uri http://localhost:8000/v1/agents/worker-agent/invoke `
  -Headers @{ Authorization = "Bearer $token" } `
  -ContentType application/json `
  -Body '{"session_id":"s1","trace_id":"t1","payload":{"task":"demo"}}'
```

## Music workshop example

The music workshop is an API-first multi-agent workflow. The user provides a prompt, the
workshop agent asks for missing music requirements, and then delegates to specialist agents
for lyrics, arrangement, composition, cover direction, and final song-generation prompts.

Optional Qwen/DashScope model configuration can be placed in a local `.env` file. `.env` is
ignored by git.

```powershell
MUSIC_WORKSHOP_MODEL_MODE=live
DASHSCOPE_API_KEY=<your-qwen-api-key>
QWEN_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
QWEN_MODEL=qwen-plus
```

Without `MUSIC_WORKSHOP_MODEL_MODE=live`, the agents use deterministic local templates.

Specialist agents can also try Deep Agents internally while keeping the Gateway/A2A
service boundary unchanged:

```powershell
pip install -e .[runtime,dev]
MUSIC_WORKSHOP_AGENT_ENGINE=deepagents
```

With `MUSIC_WORKSHOP_AGENT_ENGINE=deepagents`, each specialist first attempts
`DeepAgentRuntime.from_prompt(...)` and accepts the result only when it returns the required
JSON shape. If Deep Agents is unavailable or returns invalid JSON, the agent falls back to
Qwen live JSON generation, then to the local template.

Start the specialist services:

```powershell
uvicorn examples.music_workshop.lyrics_main:app --host 0.0.0.0 --port 8021
uvicorn examples.music_workshop.arrangement_main:app --host 0.0.0.0 --port 8022
uvicorn examples.music_workshop.composition_main:app --host 0.0.0.0 --port 8023
uvicorn examples.music_workshop.cover_main:app --host 0.0.0.0 --port 8024
uvicorn examples.music_workshop.song_summary_main:app --host 0.0.0.0 --port 8025
```

Start the workshop agent with a Gateway token so it can delegate:

```powershell
$token = python -c "import jwt; print(jwt.encode({'sub':'u1','tenant_id':'t1','scopes':['agent:invoke','gateway:register']}, 'dev-secret', algorithm='HS256'))"
$env:MUSIC_WORKSHOP_GATEWAY_TOKEN = $token
uvicorn examples.music_workshop.workshop_main:app --host 0.0.0.0 --port 8020
```

Initial request:

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://localhost:8000/v1/agents/music-workshop-agent/invoke `
  -Headers @{ Authorization = "Bearer $token" } `
  -ContentType application/json `
  -Body '{"session_id":"s1","trace_id":"t1","payload":{"prompt":"我想写一首关于城市夜归的歌"}}'
```

Continue by resubmitting the original prompt plus accumulated answers. A value of `不清楚`
is accepted and will be filled from a random template pool; pass `random_seed` for a
repeatable selection.

```powershell
Invoke-RestMethod `
  -Method Post `
  -Uri http://localhost:8000/v1/agents/music-workshop-agent/invoke `
  -Headers @{ Authorization = "Bearer $token" } `
  -ContentType application/json `
  -Body '{"session_id":"s1","trace_id":"t1","payload":{"prompt":"我想写一首关于城市夜归的歌","random_seed":7,"answers":{"genre":"电子流行","emotion":"孤独但不绝望","structure":"不清楚","arrangement_feel":"轻电子律动","cover_feel":"夜色霓虹"}}}'
```

## Persistence note

The v1 code exposes the storage boundaries from the plan. In-memory state is used by default for local development and tests. Set `AGENT_GATEWAY_POSTGRES_DSN` and `AGENT_GATEWAY_REDIS_URL` to enable the Postgres/Redis-backed Gateway state.
