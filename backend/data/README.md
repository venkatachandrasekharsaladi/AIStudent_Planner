# Backend data artefacts

Place the artefacts exported from the existing Google Colab notebook in this directory:

- `student_data.csv`
- `risk_model.joblib`
- `chroma_db/`

The Chroma directory must contain the persisted `student_learning_resources` collection created with `sentence-transformers/all-MiniLM-L6-v2`.

Do not add API keys or private student data to this repository. The current notebook generates synthetic demonstration records; label them as synthetic in any demo or report.

The backend will report `not_ready` on `/health` until these files and the backend-host `GOOGLE_API_KEY` secret are available.
