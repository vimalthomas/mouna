"""In-app study: each participant's current step, and their answers

Revision ID: 0007
Revises: 0006
Create Date: 2026-12-27

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0007"
down_revision: Union[str, None] = "0006"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.create_table(
        "study_sessions",
        sa.Column("participant_id", sa.Integer(), sa.ForeignKey("participants.id"), primary_key=True),
        sa.Column("step", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="active"),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("step_started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_table(
        "study_answers",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("participant_id", sa.Integer(), sa.ForeignKey("participants.id"), nullable=False),
        sa.Column("step", sa.String(length=32), nullable=False),
        sa.Column("key", sa.String(length=64), nullable=False),
        sa.Column("value", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("participant_id", "step", "key", name="uq_study_answer"),
    )
    op.create_index("ix_study_answers_participant_id", "study_answers", ["participant_id"])


def downgrade() -> None:
    op.drop_index("ix_study_answers_participant_id", table_name="study_answers")
    op.drop_table("study_answers")
    op.drop_table("study_sessions")
