"""Study participants (P1, P2, ...) who sign in with one-time codes; replaces access_codes

Revision ID: 0005
Revises: 0004
Create Date: 2026-12-26

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0005"
down_revision: Union[str, None] = "0004"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_index("ix_access_codes_redeemed_by", table_name="access_codes")
    op.drop_index("ix_access_codes_code", table_name="access_codes")
    op.drop_table("access_codes")
    op.create_table(
        "participants",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("label", sa.String(length=20), nullable=False),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id"), nullable=False),
        sa.Column("ai_enabled", sa.Boolean(), nullable=False, server_default="1"),
        sa.Column("active", sa.Boolean(), nullable=False, server_default="1"),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_login_at", sa.DateTime(timezone=True), nullable=True),
        sa.UniqueConstraint("user_id", name="uq_participants_user_id"),
    )
    op.create_index("ix_participants_label", "participants", ["label"], unique=True)
    op.create_table(
        "participant_codes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("participant_id", sa.Integer(), sa.ForeignKey("participants.id"), nullable=False),
        sa.Column("code", sa.String(length=16), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("cancelled", sa.Boolean(), nullable=False, server_default="0"),
    )
    op.create_index("ix_participant_codes_code", "participant_codes", ["code"], unique=True)
    op.create_index("ix_participant_codes_participant_id", "participant_codes", ["participant_id"])


def downgrade() -> None:
    op.drop_index("ix_participant_codes_participant_id", table_name="participant_codes")
    op.drop_index("ix_participant_codes_code", table_name="participant_codes")
    op.drop_table("participant_codes")
    op.drop_index("ix_participants_label", table_name="participants")
    op.drop_table("participants")
    op.create_table(
        "access_codes",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("code", sa.String(length=32), nullable=False),
        sa.Column("label", sa.String(length=100), nullable=False, server_default=""),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("created_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=True),
        sa.Column("redeemed_by", sa.Integer(), sa.ForeignKey("users.id"), nullable=True),
        sa.Column("redeemed_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("revoked", sa.Boolean(), nullable=False, server_default="0"),
    )
    op.create_index("ix_access_codes_code", "access_codes", ["code"], unique=True)
    op.create_index("ix_access_codes_redeemed_by", "access_codes", ["redeemed_by"])
