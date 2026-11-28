# SOLARGUARD

AI-based solar farm health inspection using RGB, thermal and RGB + thermal fusion models,
with Grad-CAM explanations, severity scoring, maintenance priorities, inspection history,
user feedback and downloadable reports.

Full design: [docs/SOLARGUARD_Blueprint.md](docs/SOLARGUARD_Blueprint.md)

## Project structure

| Folder | Contents |
|---|---|
| `backend/` | FastAPI API, SQLAlchemy models, Alembic migrations |
| `ml/` | Inference pipeline, training scripts, configs, data and weights |
| `frontend/` | React (Vite) + Tailwind web app |
| `docs/` | Blueprint and report material |

## First-time setup

1. Create the PostgreSQL user and database `solarguard` (pgAdmin).
2. Copy `.env.example` to `.env` and set your database password.
3. Python environment:
   ```
   python -m venv .venv
   .venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132
   .venv\Scripts\pip install -r requirements.txt
   ```
4. Create the database tables:
   ```
   cd backend
   ..\.venv\Scripts\alembic upgrade head
   ```
5. Frontend packages:
   ```
   cd frontend
   npm install
   ```

## Run (two terminals)

**Backend** (http://127.0.0.1:8000, API docs at /docs):
```
cd backend
..\.venv\Scripts\uvicorn app.main:app --reload
```

**Frontend** (http://localhost:5173):
```
cd frontend
npm run dev
```

## Database changes

After editing a model in `backend/app/models/`:
```
cd backend
..\.venv\Scripts\alembic revision --autogenerate -m "describe change"
..\.venv\Scripts\alembic upgrade head
```

## API

Base URL `/api/v1`, JWT bearer token. Interactive docs: http://127.0.0.1:8000/docs

| Method | Endpoint | Purpose |
|---|---|---|
| POST | `/auth/register`, `/auth/login` | Create an account / sign in (login is a form: `username` = email, `password`) |
| GET | `/auth/me` | Current user |
| GET, POST | `/farms` | List / create farms |
| GET, PUT, DELETE | `/farms/{id}` | Farm details |
| GET | `/farms/{id}/inspections` | Inspections of a farm, newest first |
| POST | `/inspections` | Multipart upload: `farm_id`, `mode` (rgb, thermal, fusion), `rgb` and / or `thermal` file. Returns at once; the analysis runs in the background |
| GET | `/inspections/{id}/status` | Progress (status, stage, percent, error message) |
| GET | `/inspections/{id}` | Summary, images and all panel results |
| GET | `/inspections/{id}/map` | Panel outlines with class and severity level |
| GET | `/inspections/{id}/priority` | Ranked maintenance list + panels needing manual inspection |
| GET | `/panels/{id}` | Panel detail: probabilities, affected cells, crops, Grad-CAM |
| DELETE | `/inspections/{id}` | Delete an inspection and its files |
| PATCH | `/panels/{id}/task` | Maintenance status (open, scheduled, resolved), assignee, notes |
| GET | `/panels/{id}/history` | Severity of the same grid position over all inspections |
| GET | `/tasks?levels=critical,high&limit=` | Open / scheduled tasks across your farms (latest inspection of each), highest priority first, with counts per level |
| POST | `/panels/{id}/feedback` | Report a wrong prediction (correct class or "not a panel") |
| GET | `/farms/{id}/history` | Finished inspections with counts for the timeline |
| GET | `/farms/{id}/compare?a=&b=` | Panel-by-panel changes between two inspections |
| POST | `/inspections/{id}/reports?format=pdf` | Create a report: pdf, csv, json or zip |
| GET | `/inspections/{id}/reports`, `/reports/{id}/download` | List / download reports (login required) |
| GET | `/models/metrics` | Models in use and their stored test results |
| GET | `/admin/feedback`, `/admin/feedback/stats`, `/admin/feedback/export` | Admin: corrections, statistics, ZIP of approved corrections |
| PATCH | `/admin/feedback/{id}` | Admin: approve or reject a correction |

Stored images are served under `/files/...`. Each inspection folder has a random token in its
name, so links cannot be guessed, but anyone who has a link can open it without signing in.

Make an account an admin (from the `backend` folder):
```
..\.venv\Scripts\python -m app.make_admin someone@example.com
```

## Tests

```
cd backend
..\.venv\Scripts\python -m pytest tests -q
```

`tests/test_roundtrip.py` uploads a real image pair through the API, runs the real pipeline and
checks the stored results. It uses the real database with temporary users and removes them.

## Run the pipeline without the web app

```
.venv\Scripts\python -m ml.pipeline.run_pipeline --mode fusion --rgb a.jpg --thermal b.jpg --out out_dir
```

## Web app pages

Sign in / register, farms dashboard, farm page (timeline chart, inspections), new inspection
(model choice, drag-and-drop upload, progress bar), inspection results (summary, charts, farm
map, priority list, all panels, reports), panel detail (crops, Grad-CAM, affected cells,
probabilities, maintenance status, feedback), compare inspections, feedback review (admin) and
models. Source: `frontend/src/pages` and `frontend/src/components`.
