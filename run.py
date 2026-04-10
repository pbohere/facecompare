import uvicorn

from app.core.config import get_settings


def main() -> None:
    settings = get_settings()
    uvicorn.run(
        "app.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.app_reload,
        workers=settings.app_workers if not settings.app_reload else 1,
        log_level=settings.app_log_level,
        access_log=settings.app_access_log,
    )


if __name__ == "__main__":
    main()
