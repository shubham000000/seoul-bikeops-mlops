"""create predictions and actuals"""

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None

TIME = sa.DateTime(timezone=True)


def upgrade() -> None:
    op.create_table(
        "predictions",
        sa.Column("prediction_id", sa.String(64), nullable=False),
        sa.Column("created_at", TIME, server_default=sa.text("now()"), nullable=False),
        sa.Column("request_id", sa.String(64), nullable=True),
        sa.Column("forecast_time", TIME, nullable=False),
        sa.Column("horizon_hours", sa.Integer(), nullable=False),
        sa.Column("predicted", sa.Float(), nullable=False),
        sa.Column("lower", sa.Float(), nullable=False),
        sa.Column("upper", sa.Float(), nullable=False),
        sa.Column("model_name", sa.String(100), nullable=False),
        sa.Column("model_version", sa.String(20), nullable=False),
        sa.Column("is_holiday", sa.Boolean(), nullable=False),
        sa.Column("weather", postgresql.JSONB(), nullable=False),
        sa.CheckConstraint(
            "lower <= predicted AND predicted <= upper",
            name=op.f("ck_predictions_interval_order"),
        ),
        sa.PrimaryKeyConstraint("prediction_id", name=op.f("pk_predictions")),
    )
    for columns in (
        ["created_at"],
        ["forecast_time"],
        ["model_name", "model_version", "forecast_time"],
    ):
        op.create_index(op.f("ix_predictions_" + "_".join(columns)), "predictions", columns)

    op.create_table(
        "actuals",
        sa.Column("time", TIME, nullable=False),
        sa.Column("rentals", sa.Integer(), nullable=False),
        sa.Column("is_functioning_day", sa.Boolean(), nullable=False),
        sa.Column("recorded_at", TIME, server_default=sa.text("now()"), nullable=False),
        sa.CheckConstraint("rentals >= 0", name=op.f("ck_actuals_rentals_not_negative")),
        sa.PrimaryKeyConstraint("time", name=op.f("pk_actuals")),
    )


def downgrade() -> None:
    op.drop_table("actuals")
    op.drop_table("predictions")
