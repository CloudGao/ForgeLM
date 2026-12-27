"""ForgeLM V2 entrypoint. No ORM initialization or legacy worker startup."""

import os

import uvicorn

from .config import get_settings
from .v2.app import create_app


def run():
    settings = get_settings()
    server = uvicorn.Server(
        uvicorn.Config(
            create_app(),
            host=settings.api_host,
            port=int(os.environ.get("LLM_PLATFORM_API_PORT", "8100")),
            workers=1,
        )
    )
    server.config.app.state.control_plane_server = server
    server.run()


if __name__ == "__main__":
    run()
elif __name__ != "__mp_main__":
    app = create_app()
