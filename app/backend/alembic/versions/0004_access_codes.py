"""Study access codes: who gets the AI features (coach wording, chat, AI stories)

Revision ID: 0004
Revises: 0003
Create Date: 2026-12-26

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = "0004"
down_revision: Union[str, None] = "0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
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
    # one ACTIVE code per account is enforced in code; revoked codes keep who used them
    op.create_index("ix_access_codes_redeemed_by", "access_codes", ["redeemed_by"])


def downgrade() -> None:
    op.drop_index("ix_access_codes_redeemed_by", table_name="access_codes")
    op.drop_index("ix_access_codes_code", table_name="access_codes")
    op.drop_table("access_codes")
