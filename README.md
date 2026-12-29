# CivicEye AI — Backend (FastAPI + MySQL 8 + Multimodal AI)

## 1. Setup on Windows

```powershell
cd backend
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set your **MySQL 8.0** password (and a strong `SECRET_KEY`):

```powershell
Copy-Item .env.example .env
```

```env
DATABASE_URL="mysql+pymysql://root:YOUR_PASSWORD@localhost:3306/civiceye_ai?charset=utf8mb4"
```

*(Note: `cryptography` is included in `requirements.txt` so PyMySQL works with MySQL 8's default `caching_sha2_password` auth.)*

## 2. Initialize MySQL Database & Seed Demo Data

Make sure your **MySQL80** service is running, then run:

```powershell
python -m scripts.init_db
```

This creates the `civiceye_ai` database (`utf8mb4`), creates all tables, and seeds 5 municipal departments plus demo accounts:

- **Admin**: `admin@civiceye.ai` / `Admin@123`
- **Roads Staff**: `roads.staff@civiceye.ai` / `Staff@123`
- **Sanitation Staff**: `sanitation.staff@civiceye.ai` / `Staff@123`
- **Water Staff**: `water.staff@civiceye.ai` / `Staff@123`
- **Drainage Staff**: `drainage.staff@civiceye.ai` / `Staff@123`
- **Citizen**: `citizen@civiceye.ai` / `Citizen@123`

## 3. Run the Backend Server

```powershell
uvicorn app.main:app --reload --port 8000
```

Open interactive Swagger docs at: `http://localhost:8000/docs`

## 4. Enable Full Local AI Models (Optional Phase 2–3)

```powershell
pip install -r requirements-ai.txt
```

And drop your fine-tuned YOLO weights into `ml_training/weights/best.pt` (see `ml_training/README.md`).

Without `requirements-ai.txt`, the backend still runs end-to-end with deterministic keyword + 384-d hash-embedding NLP/duplicate detection, explainable severity scoring, SLA tracking, department routing, and admin/staff workflows. Each analysis transparently records its active engine name in `ai_analyses`.

## 5. Run Tests

```powershell
pytest -v
```
