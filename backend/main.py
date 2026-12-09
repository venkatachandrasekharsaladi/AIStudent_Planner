"""FastAPI adapter for the exact four-agent workflow in the Colab notebook."""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
import threading
import zipfile
from pathlib import Path
from typing import Optional, TypedDict

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
import chromadb
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from langgraph.graph import StateGraph, START, END

BASE_DIR = Path(os.getenv("PLANNER_DATA_DIR", Path(__file__).resolve().parent / "data"))
ARCHIVE_PATH = BASE_DIR / "ai_student_planner.zip"
STUDENTS_PATH = BASE_DIR / "student_data.csv"
MODEL_PATH = BASE_DIR / "risk_model.joblib"
DB_PATH = BASE_DIR / "student_planner.db"
CHROMA_PATH = BASE_DIR / "chroma_db"
COLLECTION = "student_learning_resources"
FEATURES = [
    "previous_grade", "attendance", "study_hours_per_week",
    "available_hours_per_week", "assignment_count", "completed_assignments",
    "days_to_deadline", "workload_hours", "late_submissions", "workload_pressure"
]

class StudentState(TypedDict, total=False):
    student_id: str
    student_profile: dict
    question: str
    progress_update: str
    performance_report: str
    risk_probability: float
    study_plan: str
    retrieved_context: str
    learning_answer: str
    monitoring_report: str

class RunRequest(BaseModel):
    student_id: str = Field(min_length=1, max_length=64)
    question: str = Field(default="How should I prioritise my study this week?", max_length=5000)
    progress_update: str = Field(default="No progress update supplied yet.", max_length=5000)
    available_hours_per_week: Optional[int] = Field(default=None, ge=1, le=80)

app = FastAPI(title="AI Student Planner API", version="1.1.0")
origins = [x.strip() for x in os.getenv(
    "ALLOWED_ORIGINS",
    "https://venkatachandrasekharsaladi.github.io,http://localhost:8501"
).split(",") if x.strip()]
app.add_middleware(
    CORSMiddleware, allow_origins=origins, allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"], allow_headers=["Content-Type", "Authorization"]
)

students = None
risk_model = None
retriever = None
rag_documents = []
rag_vectorizer = None
rag_matrix = None
llm = None
student_graph = None
initialisation_error = None
initialisation_status = "starting"
initialisation_stage = "Waiting for startup"

def extract_archive_if_needed():
    required = [STUDENTS_PATH, MODEL_PATH, DB_PATH, CHROMA_PATH]
    if all(p.exists() for p in required):
        return
    if not ARCHIVE_PATH.exists():
        missing = [p.name for p in required if not p.exists()]
        raise RuntimeError(
            "Missing artefacts: " + ", ".join(missing) +
            ". Upload ai_student_planner.zip to backend/data/ in the GitHub repository."
        )
    BASE_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(ARCHIVE_PATH) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError(f"Artifact ZIP failed integrity check at {bad}")
        # Reject paths escaping the data directory.
        root = BASE_DIR.resolve()
        for member in archive.infolist():
            target = (BASE_DIR / member.filename).resolve()
            if target != root and root not in target.parents:
                raise RuntimeError("Unsafe path in artifact ZIP")
        archive.extractall(BASE_DIR)
    missing = [p.name for p in required if not p.exists()]
    if missing:
        raise RuntimeError("Archive extracted but required artefacts are missing: " + ", ".join(missing))

def stringify(content):
    if isinstance(content, list):
        return "\n".join(str(x.get("text", x)) if isinstance(x, dict) else str(x) for x in content)
    return str(content)

def gemini(prompt: str) -> str:
    result = llm.invoke(prompt)
    return stringify(result.content)

def profile_for(student_id: str) -> dict:
    row = students.loc[students.student_id.astype(str) == student_id]
    if row.empty:
        raise ValueError(f"Unknown student ID: {student_id}")
    return row.iloc[0].to_dict()

def rag_search(query: str) -> str:
    if not rag_documents or rag_vectorizer is None or rag_matrix is None:
        raise RuntimeError("Learning knowledge base is not ready.")
    query_vector = rag_vectorizer.transform([query])
    scores = cosine_similarity(query_vector, rag_matrix).ravel()
    best = scores.argsort()[::-1][:3]
    return "\n\n".join(rag_documents[i] for i in best if scores[i] > 0) or rag_documents[0]

# Agent implementations are kept faithful to notebook cells 9, 12, 14 and 16.
def performance_agent(state: StudentState):
    p = state["student_profile"]
    row = pd.DataFrame([{key: p[key] for key in FEATURES}])
    probability = float(risk_model.predict_proba(row)[0][1])
    report = gemini(f"""Analyse this student profile: {json.dumps(p, default=str)}
Random Forest risk probability: {probability:.2f}
Identify strengths, concerns and practical next steps. Explain that this is a model estimate,
not a diagnosis or certainty.""")
    return {"risk_probability": probability, "performance_report": report}

def planning_agent(state: StudentState):
    p = state["student_profile"]
    plan = gemini(f"""Create a realistic 7-day study plan.
Student data: {json.dumps(p, default=str)}
Performance analysis: {state.get('performance_report', '')}
Respect available_hours_per_week; prioritise imminent deadlines and learning gaps;
include short actionable tasks, breaks and buffer time. Do not invent assignment names
or exam dates that are not in the data.""")
    return {"study_plan": plan}

def learning_agent(state: StudentState):
    question = state.get("question", "How can I improve my study routine?")
    context = rag_search(question)
    answer = gemini(f"""Answer using this retrieved learning material:
{context}
Student question: {question}
If the material does not contain the answer, say so and label any general guidance.
Be supportive and actionable.""")
    return {"retrieved_context": context, "learning_answer": answer}

def monitoring_agent(state: StudentState):
    report = gemini(f"""Review progress update: {state.get('progress_update', 'No update supplied')}
Previous study plan: {state.get('study_plan', 'No plan supplied')}
Performance analysis: {state.get('performance_report', '')}
Summarise completed and outstanding work and recommend adjustments.
If information is missing, ask for it instead of inventing details.""")
    return {"monitoring_report": report}

def initialise():
    global students, risk_model, retriever, rag_documents, rag_vectorizer, rag_matrix, llm, student_graph, initialisation_error, initialisation_status, initialisation_stage
    initialisation_status = "initialising"
    initialisation_stage = "Checking API key and extracting artefacts"
    try:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is not configured as a backend secret.")
        extract_archive_if_needed()
        students = pd.read_csv(STUDENTS_PATH)
        initialisation_stage = "Loading trained Random Forest model"
        missing_columns = [c for c in ["student_id", *FEATURES] if c not in students.columns]
        if missing_columns:
            raise RuntimeError("CSV missing required columns: " + ", ".join(missing_columns))
        risk_model = joblib.load(MODEL_PATH)
        initialisation_stage = "Opening ChromaDB learning collection"
        if getattr(risk_model, "n_features_in_", None) != len(FEATURES):
            raise RuntimeError("Loaded model does not have the expected 10 input features.")
        chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))
        collection = chroma_client.get_collection(name=COLLECTION)
        initialisation_stage = "Reading ChromaDB learning documents"
        stored = collection.get(include=["documents"])
        rag_documents = [doc for doc in (stored.get("documents") or []) if doc]
        if not rag_documents:
            raise RuntimeError(f"ChromaDB collection '{COLLECTION}' is empty or missing.")
        initialisation_stage = f"Preparing retrieval index ({len(rag_documents)} documents)"
        rag_vectorizer = TfidfVectorizer(stop_words="english")
        rag_matrix = rag_vectorizer.fit_transform(rag_documents)
        retriever = collection
        initialisation_stage = "Preparing Gemini client (API calls happen only when an agent runs)"
        llm = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
            google_api_key=api_key, max_retries=2, timeout=90
        )
        initialisation_stage = "Compiling four-agent LangGraph workflow"
        graph = StateGraph(StudentState)
        graph.add_node("performance", performance_agent)
        graph.add_node("planning", planning_agent)
        graph.add_node("learning", learning_agent)
        graph.add_node("monitoring", monitoring_agent)
        graph.add_edge(START, "performance")
        graph.add_edge("performance", "planning")
        graph.add_edge("planning", "learning")
        graph.add_edge("learning", "monitoring")
        graph.add_edge("monitoring", END)
        student_graph = graph.compile()
        initialisation_error = None
        initialisation_status = "ready"
        initialisation_stage = "All four agents ready"
    except Exception as exc:
        student_graph = None
        initialisation_error = f"{type(exc).__name__}: {exc}"
        initialisation_status = "failed"
        initialisation_stage = "Initialisation failed"

@app.on_event("startup")
def on_startup():
    # Do not block Uvicorn's startup while downloading/loading sentence-transformers.
    # Render can detect the listening port immediately; /health reports readiness separately.
    threading.Thread(target=initialise, name="planner-initialiser", daemon=True).start()

@app.get("/")
def root():
    return {"service": "AI Student Planner API", "docs": "/docs", "health": "/health"}

@app.get("/health")
def health():
    return {
        "status": initialisation_status,
        "graph_ready": student_graph is not None,
        "student_count": 0 if students is None else len(students),
        "error": initialisation_error,
        "stage": initialisation_stage,
        "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    }

@app.get("/students")
def list_students():
    if students is None:
        raise HTTPException(503, detail=initialisation_error or f"Backend {initialisation_status}; try again when /health reports ready.")
    return {"students": students.student_id.astype(str).tolist()}

@app.post("/run")
def run_agents(request: RunRequest):
    if student_graph is None:
        raise HTTPException(503, detail=initialisation_error or f"Backend {initialisation_status}; try again when /health reports ready.")
    try:
        profile = profile_for(request.student_id)
        # Keep notebook agent functions unchanged; apply the UI's optional hour override
        # to the profile object passed into the original planning prompt.
        if request.available_hours_per_week is not None:
            profile["available_hours_per_week"] = request.available_hours_per_week
        state = {
            "student_id": request.student_id,
            "student_profile": profile,
            "question": request.question,
            "progress_update": request.progress_update
        }
        output = student_graph.invoke(state)
        # Persist monitoring input to the SQLite progress_log created by notebook cell 19.
        with sqlite3.connect(DB_PATH, timeout=10) as con:
            con.execute(
                "INSERT INTO progress_log (student_id, update_text) VALUES (?, ?)",
                (request.student_id, request.progress_update)
            )
        return {
            "student_id": request.student_id,
            "student_profile": profile,
            "risk_probability": output.get("risk_probability"),
            "performance_report": output.get("performance_report"),
            "study_plan": output.get("study_plan"),
            "retrieved_context": output.get("retrieved_context"),
            "learning_answer": output.get("learning_answer"),
            "monitoring_report": output.get("monitoring_report"),
            "agent_status": {
                "performance": bool(output.get("performance_report")),
                "planning": bool(output.get("study_plan")),
                "learning": bool(output.get("learning_answer")),
                "monitoring": bool(output.get("monitoring_report"))
            }
        }
    except ValueError as exc:
        raise HTTPException(404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(500, detail=f"Agent workflow failed: {type(exc).__name__}: {exc}")
