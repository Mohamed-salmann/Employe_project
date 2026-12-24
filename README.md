# AI-Based Employee PPE Compliance Monitoring System

Upload an MP4, AVI or MOV video and the system:

1. **Detects employees** with YOLO pose (`yolo11n-pose.pt`).
2. **Tracks** each employee with ByteTrack to assign a stable pseudonymous tracking ID.
3. **Detects PPE** with a dedicated PPE model (`ppe_yolov8n.pt`: mask, gloves, helmet, goggles).
4. **Assesses each PPE item** as `detected`, `missing`, `incorrectly_worn` or `unable_to_determine` using pose visibility, resolution, lighting and occlusion gates.
5. **Evaluates configurable SOP rules** (global or designated work-area zones).
6. **Confirms continuous violations** and creates deduplicated incident alerts with screenshots, clips and reports.
7. **Runs supplementary VideoChat3-4B analysis** without overriding detector/SOP decisions.
8. Streams results to a **React dashboard** with KPIs, employee tracks, alerts, incident history and SOP management.

> **Primary rule:** PPE compliance comes from the dedicated detector plus pose/SOP logic. VideoChat3-4B is supplementary evidence only.

## Stack

- Backend: FastAPI, SQLAlchemy, SQLite, Ultralytics YOLO, supervision, ByteTrack (`trackers`), OpenCV, PyTorch, Transformers
- Frontend: React, Vite, lucide-react
- Models: `backend/models/yolo11n-pose.pt`, `backend/models/ppe_yolov8n.pt`

## Run

```powershell
cd backend
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

In another terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. For production, build the frontend and let FastAPI serve `frontend/dist`:

```powershell
cd frontend
npm run build
```

## Configuration

Environment variables use the `PPE_` prefix. Important settings:

- `PPE_DATA_DIR` — SQLite DB and job media root (`backend/data`)
- `PPE_MODELS_DIR` — model directory (`backend/models`)
- `PPE_DB_PATH` — SQLite file (`<data_dir>/ppe_ai.db`)
- `PPE_JOBS_DIR` — per-job media root (`<data_dir>/jobs`)
- `PPE_FRAME_STRIDE` — process every Nth frame
- `PPE_MAX_UPLOAD_MB` — upload size limit
- `PPE_VIDEOCHAT3_BACKEND` — `disabled` (default), `http`, `local`, or `mock`
- `PPE_VIDEOCHAT3_ENDPOINT` — required for `http`
- `PPE_VIDEOCHAT3_MODEL` — model id, default `MCG-NJU/VideoChat3-4B`
- `PPE_CORS_ORIGINS` — comma-separated CORS origins
- `PPE_FRONTEND_DIR` — built React dashboard directory

VideoChat3 backends:

- `disabled` (default): returns `status="unavailable"` with a clear explanation; no model load or network.
- `http`: POSTs the incident clip to a GPU inference server.
- `local`: loads `MCG-NJU/VideoChat3-4B` locally; intended for CUDA.
- `mock`: explicit test/mock backend only.

## API

- `GET /api/health`
- `GET /api/meta`
- `POST /api/videos/upload`
- `GET /api/jobs`, `GET /api/jobs/{id}`, `DELETE /api/jobs/{id}`
- `GET /api/jobs/{id}/tracks`
- `GET /api/jobs/{id}/report`
- `GET /api/dashboard?job_id=`
- `GET /api/alerts`, `GET /api/alerts/{id}`
- `PATCH /api/alerts/{id}/review`
- `POST /api/alerts/{id}/reanalyze`
- `GET/POST/PUT/DELETE /api/sop/rules`
- `GET/POST/PUT/DELETE /api/sop/zones`
- `/media/jobs/...`

## Testing

```powershell
cd backend
python -m pytest backend/tests -q
```

Current suite: 150 tests pass. Coverage includes:

- PPE assessment: compliant, missing mask, missing gloves, multiple missing items, partial visibility, occlusion, multiple employees, low resolution, lighting variation
- Pipeline scenarios with fake detectors
- Alert deduplication and review workflow
- Employee tracking
- SOP compliance and zone rules
- Video processing
- VideoChat3 unavailable/mock/error behavior
- API integration: upload, jobs, tracks, dashboard, reports, SOP CRUD, validation, review, reanalysis, deletion
- Real model smoke test on shipped YOLO weights and PPE dataset images

Frontend build:

```powershell
cd frontend
npm run build
```

## Architecture

```text
React dashboard
  -> FastAPI main.py
       -> PipelineService (single worker)
            -> VideoProcessor
            -> EmployeeDetector (YOLO pose)
            -> EmployeeTracker (ByteTrack)
            -> PPEDetector (YOLO PPE)
            -> PPEAssessor
            -> SOPComplianceEngine
            -> AlertManager
            -> VideoChat3Analyzer
            -> ReportGenerator
       -> SQLite (ppe_ai.db)
       -> /media/jobs/<job>/...
```

## Notes

- PPE scope is intentionally limited to `mask`, `gloves`, `helmet`, and `goggles`.
- Uncertain detections are reported as `unable_to_determine`, not as missing.
- VideoChat3-4B never overrides detector or SOP decisions.
- Legacy road vehicle counting code, assets, demo data and the old `road_ai.db` have been removed.