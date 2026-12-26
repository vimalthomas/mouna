"""Attempts remember their part results and what the coach said (history-aware coaching)

Revision ID: 0006
Revises: 0005
Create Date: 2026-12-26

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0006"
down_revision: Union[str, None] = "0005"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

COLS = [("parts", sa.Text()), ("verdict", sa.String(16)), ("coach_kind", sa.String(16)),
        ("coach_focus", sa.String(16)), ("coach_source", sa.String(12)), ("coach_text", sa.Text())]


def upgrade() -> None:
    with op.batch_alter_table("attempts") as b:
        for name, typ in COLS:
            b.add_column(sa.Column(name, typ, nullable=True))


def downgrade() -> None:
    with op.batch_alter_table("attempts") as b:
        for name, _ in reversed(COLS):
            b.drop_column(name)
