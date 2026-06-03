from __future__ import annotations

import os

from agents_platform_sdk.server import create_agent_app
from examples.music_workshop.agent import create_workshop_agent


app = create_agent_app(
    create_workshop_agent(
        gateway_url=os.getenv("AGENT_GATEWAY_URL", "http://localhost:8000"),
        gateway_token=os.getenv("MUSIC_WORKSHOP_GATEWAY_TOKEN"),
    )
)
