"""Give an existing account the admin role (needed for the feedback review pages).

Run from the backend folder:
    ..\.venv\Scripts\python -m app.make_admin someone@example.com
"""
import sys

from sqlalchemy import select

from app.database import SessionLocal
from app.models import User
from app.models.enums import UserRole


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit("usage: python -m app.make_admin <email>")
    with SessionLocal() as db:
        user = db.scalar(select(User).where(User.email == sys.argv[1].strip().lower()))
        if user is None:
            sys.exit("No account with that email.")
        user.role = UserRole.ADMIN
        db.commit()
        print(f"{user.email} is now an admin.")


if __name__ == "__main__":
    main()
