"""users.is_active (admin can disable an account)

Revision ID: b7d2e4a91c05
Revises: 8cc391620cc9
Create Date: 2026-11-21

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa

revision: str = 'b7d2e4a91c05'
down_revision: Union[str, Sequence[str], None] = '8cc391620cc9'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('users', sa.Column('is_active', sa.Boolean(), server_default=sa.true(), nullable=False))


def downgrade() -> None:
    op.drop_column('users', 'is_active')
