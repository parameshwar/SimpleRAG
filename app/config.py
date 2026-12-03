from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    app_name: str = "My FastAPI Application"
    agent_model: str = "anthropic:claude-haiku-5-5"

settings = Settings()