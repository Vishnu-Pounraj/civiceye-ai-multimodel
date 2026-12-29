"""
Initialize the MySQL database (`civiceye_ai`), create all tables, and seed demo data.

Usage (from backend/ directory after updating .env):
    python -m scripts.init_db
"""

import sys
from urllib.parse import urlparse

import pymysql

from app.core.config import settings
from app.core.database import Base, SessionLocal, engine
import app.models  
from scripts.seed_data import seed_demo_users, seed_departments


def ensure_mysql_database_exists() -> None:
    url = settings.DATABASE_URL
    if not url.startswith("mysql"):
        return

    parsed = urlparse(url.replace("mysql+pymysql://", "mysql://"))
    db_name = parsed.path.lstrip("/").split("?")[0]
    if not db_name:
        raise ValueError("DATABASE_URL is missing a database name.")

    conn = pymysql.connect(
        host=parsed.hostname or "localhost",
        port=parsed.port or 3306,
        user=parsed.username or "",
        password=parsed.password or "",
        charset="utf8mb4",
    )
    try:
        with conn.cursor() as cursor:
            cursor.execute(
                f"CREATE DATABASE IF NOT EXISTS `{db_name}` "
                "CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;"
            )
        conn.commit()
        print(f"[OK] Ensured MySQL database '{db_name}' exists.")
    finally:
        conn.close()


def main() -> int:
    try:
        ensure_mysql_database_exists()
        Base.metadata.create_all(bind=engine)
        print("[OK] Created/verified all ORM tables.")

        with SessionLocal() as db:
            depts = seed_departments(db)
            seed_demo_users(db, depts)
        print("[OK] Seeded departments and demo accounts.")
        print("     Admin   : admin@civiceye.ai / Admin@123")
        print("     Staff   : roads.staff@civiceye.ai / Staff@123")
        print("     Citizen : citizen@civiceye.ai / Citizen@123")
        return 0
    except Exception as exc:
        print(f"[ERROR] Database initialization failed: {exc}")
        print("        Check MySQL 8.0 is running and DATABASE_URL in backend/.env is correct.")
        return 1


if __name__ == "__main__":
    sys.exit(main())
