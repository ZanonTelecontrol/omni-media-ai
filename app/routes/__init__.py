# Re-export the transcription router so that `from app.routes import router`
# continues to work after app/routes/ was promoted to a package.
from app.routes.transcription import router  # noqa: F401

__all__ = ["router"]
