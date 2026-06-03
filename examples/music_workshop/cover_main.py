from agents_platform_sdk.server import create_agent_app
from examples.music_workshop.agent import create_cover_agent


app = create_agent_app(create_cover_agent())
