# AI Student Planner — deployment

This repository contains a GitHub Pages dashboard and a FastAPI service running the four-agent LangGraph workflow from the Colab notebook.

## 1. Add the exported artefacts

Upload the ZIP you exported from Colab to this exact repository path:

`backend/data/ai_student_planner.zip`

The ZIP must contain these top-level entries:
- `student_data.csv`
- `risk_model.joblib`
- `student_planner.db`
- `chroma_db/`

The backend extracts and validates the archive at startup. The dataset is synthetic demonstration data; do not describe its risk predictions as clinically or institutionally validated outcomes. Do not put API keys or real student personal data in this public repository.

## 2. Deploy the backend on Render

1. Open https://render.com/ and sign in with GitHub.
2. Choose **New → Blueprint** and select `venkatachandrasekharsaladi/AIStudent_Planner`.
3. Render reads the root `render.yaml` and creates the Docker web service.
4. When prompted, enter a newly created Gemini key for the `GOOGLE_API_KEY` secret. Never reuse a key that has been pasted into a chat or committed to source control.
5. Wait for the Docker build and first startup. The first startup downloads the sentence-transformer embedding model and can take several minutes.
6. Copy the deployed service URL, e.g. `https://ai-student-planner-api.onrender.com`.

The free Render service may sleep when idle and can have cold starts. Its local filesystem is ephemeral, so SQLite progress history is not guaranteed to survive restarts/redeploys. Persistent production history requires a managed database or a paid persistent disk.

## 3. Verify the backend before connecting the page

Open `https://YOUR-SERVICE.onrender.com/health`. It must return `"status":"ok"` and `"graph_ready":true`. If it returns `not_ready`, read its `error` field and the Render logs; do not connect the frontend until this is fixed.

Open `https://YOUR-SERVICE.onrender.com/docs` and test `POST /run` with:
```json
{
  "student_id": "S0001",
  "question": "I keep missing study sessions. How can I catch up without burning out?",
  "progress_update": "Initial assessment; no tasks have been marked complete yet.",
  "available_hours_per_week": 10
}
```
A successful response must contain non-empty outputs and `agent_status.performance`, `planning`, `learning`, and `monitoring` all set to true.

## 4. Connect GitHub Pages

Open https://venkatachandrasekharsaladi.github.io/AIStudent_Planner/ and paste the backend base URL into **LangGraph backend URL** as `https://YOUR-SERVICE.onrender.com/run`, then run all four agents.

GitHub Pages serves only the static interface. Python, Random Forest, LangGraph, ChromaDB and Gemini execute on Render. Never place the Gemini key in `index.html`.

## 5. Agent fidelity

The API reproduces the notebook's four agent functions and exact sequential graph:
`START → performance → planning → learning → monitoring → END`.
The optional available-hours input updates the student profile passed to the original planning prompt. Progress submissions are inserted into the existing SQLite `progress_log` table. The graph remains sequential and does not loop from monitoring back to planning.

## 6. GitHub Pages

The existing workflow at `.github/workflows/pages.yml` deploys the static `index.html`. In GitHub repository Settings → Pages, set the source to **GitHub Actions** if it is not already configured.


## Deployment workflow note

GitHub Pages deployment artifacts now use a unique name for each workflow attempt to avoid duplicate-artifact failures when a job is retried.
