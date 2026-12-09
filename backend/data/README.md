# Backend data artefacts

Upload the exported ZIP from the Colab notebook to this directory with this exact filename:

`ai_student_planner.zip`

GitHub path: `backend/data/ai_student_planner.zip`

The archive must contain these top-level items:
- `student_data.csv`
- `risk_model.joblib`
- `student_planner.db`
- `chroma_db/`

The FastAPI service extracts and validates this archive at startup. It checks the CSV feature columns, loads the saved Random Forest model, opens the Chroma collection `student_learning_resources`, and uses the existing SQLite progress log.

The archive contains synthetic demonstration student records. Do not upload real student personal data to this public repository. Do not include API keys or other secrets in the ZIP.

The Gemini API key must be added only as the Render environment secret `GOOGLE_API_KEY`.
