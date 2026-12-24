"""The database address comes from BIKEOPS_DATABASE_URL; no password is stored in the repo."""

import os

from alembic import context
from sqlalchemy import create_engine, pool

from bikeops.database.models import Base


def run() -> None:
    url = context.config.get_main_option("sqlalchemy.url") or os.environ["BIKEOPS_DATABASE_URL"]
    engine = create_engine(url, poolclass=pool.NullPool)
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=Base.metadata)
        with context.begin_transaction():
            context.run_migrations()


if context.is_offline_mode():
    raise SystemExit("offline mode is not supported")
run()
