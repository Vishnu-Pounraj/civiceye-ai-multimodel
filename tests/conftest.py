import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.ai_pipeline import orchestrator
from app.ai_pipeline.model_registry import model_registry
from app.core.config import settings
from app.core.database import Base, get_db
from app.main import app
from app.services.storage_service import storage_service
from scripts.seed_data import seed_demo_users, seed_departments


@pytest.fixture()
def test_env(monkeypatch):
    # Disable external Nominatim calls and model downloads during fast unit tests
    monkeypatch.setattr(settings, "ENABLE_REVERSE_GEOCODING", False)
    monkeypatch.setattr(model_registry, "get_yolo", lambda: None)
    monkeypatch.setattr(model_registry, "get_whisper", lambda: None)
    monkeypatch.setattr(model_registry, "get_sentence_model", lambda: None)

    # Use isolated temp storage directory
    tmp_dir = Path(tempfile.mkdtemp(prefix="civiceye_test_"))
    monkeypatch.setattr(storage_service, "base_dir", tmp_dir)
    monkeypatch.setattr(storage_service, "raw_dir", tmp_dir / "raw")
    monkeypatch.setattr(storage_service, "annotated_dir", tmp_dir / "annotated")
    monkeypatch.setattr(storage_service, "resolutions_dir", tmp_dir / "resolutions")
    storage_service.ensure_dirs()

    # In-memory SQLite ONLY for fast unit/integration tests (production uses MySQL)
    test_engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSession = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    Base.metadata.create_all(bind=test_engine)

    with TestingSession() as db:
        depts = seed_departments(db)
        seed_demo_users(db, depts)

    def override_get_db():
        db = TestingSession()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    monkeypatch.setattr(orchestrator, "SessionLocal", TestingSession)

    with TestClient(app) as client:
        yield client, TestingSession

    app.dependency_overrides.clear()
    Base.metadata.drop_all(bind=test_engine)
