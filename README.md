# AI Student Planner — Deployment and Integration

This repository now contains a static GitHub Pages front end and a FastAPI backend adapter that runs the four-node LangGraph workflow.

## GitHub Pages frontend

Files:
- `index.html`: dashboard UI.
- `.github/workflows/pages.yml`: automatic Pages deployment on push to main.

Enable Pages in Settings → Pages if it is not already enabled. Choose GitHub Actions as the build/deployment source. After the workflow completes, open:

https://venkatachandrasekharsaladi.github.io/AIStudent_Planner/

The dashboard can receive an API URL in the backend URL field. It can also be supplied as a URL query parameter, for example:

`https://venkatachandrasekharsaladi.github.io/AIStudent_Planner/?api=https%3A%2F%2FYOUR-HOST%2Frun`

## Python backend

Files:
- `backend/main.py`: FastAPI wrapper around the four agent functions and LangGraph sequence.
- `backend/requirements.txt`: backend dependencies.
- `backend/Dockerfile`: container build.

The backend expects these artefacts inside `backend/data/` (or under the directory selected by `PLANNER_DATA_DIR`):
- `student_data.csv`
- `risk_model.joblib`
- `chroma_db/` with the `student_learning_resources` collection

Copy/export these from the output directory of the existing Colab notebook. The backend does not generate substitute artefacts. The model and vector collection must be made from the same schema/embedding setup as the notebook.

### Environment variables on the backend host

Required:
- `GOOGLE_API_KEY`: Gemini API key, configured as a secret on the backend host, never committed to Git.
Optional:
- `PLANNER_DATA_DIR`: absolute path to the directory holding the three artefacts above.
- `GEMINI_MODEL`: defaults to `gemini-3.6-flash`.
- `ALLOWED_ORIGINS`: comma-separated origins. Include `https://venkatachandrasekharsaladi.github.io`.

Start command:

`uvicorn main:app --host 0.0.0.0 --port 8000`

Health check:
- `GET /health`
- `GET /students`
- `POST /run`

### Request body

```json
{
  "student_id": "S0001",
  "question": "I keep missing study sessions. How can I catch up without burning out?",
  "progress_update": "Initial assessment; no tasks have been marked complete yet.",
  "available_hours_per_week": 10
}
```

### Returned fields

```json
{
  "student_id": "S0001",
  "student_profile": {},
  "risk_probability": 0.25,
  "performance_report": "...",
  "study_plan": "...",
  "retrieved_context": "...",
  "learning_answer": "...",
  "monitoring_report": "...",
  "agent_status": {
    "performance": true,
    "planning": true,
    "learning": true,
    "monitoring": true
  }
}
```

## What remains to make the live service work

A GitHub Pages site cannot run Python processes, Random Forest, LangGraph, ChromaDB or the Gemini API. The front end and adapter code have been committed, but a hosted backend must still be provisioned and supplied with the real Colab artefacts and Gemini secret. That hosting, secret entry and artefact upload must be completed in the hosting provider account; they are not performed by GitHub Pages.

Do not put the Gemini key in `index.html`, repository secrets exposed to client-side JavaScript, or a public file. Use backend-host environment secrets.

## Compatibility / evaluation

The adapter recreates the same model/RAG/agent sequence from the notebook, rather than loading a Python graph object serialized from Colab. Confirm that the hosted `risk_model.joblib`, CSV and Chroma collection were exported from the current notebook run. Check each returned `agent_status` value and all output fields after a request. An HTTP 200 response alone does not prove each output was populated.

The synthetic student dataset is demonstration data. Risk scores are model outputs trained on a heuristic synthetic label and should not be interpreted as validated predictions of real student outcomes.
