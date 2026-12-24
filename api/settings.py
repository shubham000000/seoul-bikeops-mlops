from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Read from environment variables that start with BIKEOPS_. See .env.example."""

    # an empty BIKEOPS_ADMIN_TOKEN= must mean "no token", not "the token is empty"
    model_config = SettingsConfigDict(env_prefix="BIKEOPS_", env_ignore_empty=True)

    log_level: str = "INFO"
    # without a token, administrative operations are switched off
    admin_token: SecretStr | None = None
    # a folder made by `make export`. Unset: read the MLflow registry directly
    champions_dir: Path | None = None
    # without a database, forecasts are served but not saved
    database_url: SecretStr | None = None
