"""create drift_checks"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None

TIME = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "drift_checks",
        sa.Column("model_name", sa.String(100), nullable=False),
        sa.Column("model_version", sa.String(20), nullable=False),
        sa.Column("window_end", TIME, nullable=False),
        sa.Column("window_start", TIME, nullable=False),
        sa.Column("checked_at", TIME, server_default=sa.text("now()"), nullable=False),
        sa.Column("status", sa.String(20), nullable=False),
        sa.Column("hours", sa.Integer(), nullable=False),
        sa.Column("scored_hours", sa.Integer(), nullable=False),
        sa.Column("mae", sa.Float(), nullable=True),
        sa.Column("naive_mae", sa.Float(), nullable=True),
        sa.Column("columns", postgresql.JSONB(), nullable=False),
        sa.PrimaryKeyConstraint(
            "model_name", "model_version", "window_end", name=op.f("pk_drift_checks")
        ),
    )


def downgrade() -> None:
    op.drop_table("drift_checks")
