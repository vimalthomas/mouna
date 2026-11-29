"""v5: ready-made stories (shared bank + stories written ahead per learner)

Revision ID: 0003
Revises: 0002
Create Date: 2026-11-29

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0003"
down_revision: Union[str, None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    with op.batch_alter_table("practice_stories") as b:
        b.add_column(sa.Column("source", sa.String(length=8), nullable=False, server_default="ai"))
        b.add_column(sa.Column("bank_key", sa.String(length=64), nullable=True))
        b.add_column(sa.Column("ready", sa.Boolean(), nullable=False, server_default="0"))
        b.add_column(sa.Column("shown_at", sa.DateTime(timezone=True), nullable=True))
        b.create_index("ix_practice_stories_bank_key", ["bank_key"])


def downgrade() -> None:
    with op.batch_alter_table("practice_stories") as b:
        b.drop_index("ix_practice_stories_bank_key")
        b.drop_column("shown_at")
        b.drop_column("ready")
        b.drop_column("bank_key")
        b.drop_column("source")
