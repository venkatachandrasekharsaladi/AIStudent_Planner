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

# Compile the graph immediately. Graph construction has no model, disk or network dependency.
def build_graph():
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
    return graph.compile()

try:
    student_graph = build_graph()
    component_status = {
        "graph": {"ready": True, "error": None},
        "random_forest": {"ready": False, "error": None},
        "chromadb": {"ready": False, "error": None},
        "gemini": {"ready": False, "error": None},
        "students": {"ready": False, "error": None},
    }
except Exception as exc:
    student_graph = None
    component_status = {
        "graph": {"ready": False, "error": f"{type(exc).__name__}: {exc}"},
        "random_forest": {"ready": False, "error": None},
        "chromadb": {"ready": False, "error": None},
        "gemini": {"ready": False, "error": None},
        "students": {"ready": False, "error": None},
    }

initialisation_error = None
initialisation_status = "initialising"
initialisation_stage = "Graph compiled; loading runtime components"
init_lock = threading.Lock()

def initialise():
    global students, risk_model, retriever, rag_documents, rag_vectorizer, rag_matrix, llm
    global initialisation_error, initialisation_status, initialisation_stage

    if not init_lock.acquire(blocking=False):
        return
    try:
        initialisation_status = "initialising"
        # Each component is loaded independently so one failure does not hide the others.
        try:
            extract_archive_if_needed()
        except Exception as exc:
            for name in ("students", "random_forest", "chromadb"):
                component_status[name] = {"ready": False, "error": f"{type(exc).__name__}: {exc}"}
        else:
            try:
                initialisation_stage = "Loading student dataset"
                loaded_students = pd.read_csv(STUDENTS_PATH)
                missing = [c for c in ["student_id", *FEATURES] if c not in loaded_students.columns]
                if missing:
                    raise RuntimeError("CSV missing required columns: " + ", ".join(missing))
                students = loaded_students
                component_status["students"] = {"ready": True, "error": None}
            except Exception as exc:
                component_status["students"] = {"ready": False, "error": f"{type(exc).__name__}: {exc}"}

            try:
                initialisation_stage = "Loading Random Forest model"
                loaded_model = joblib.load(MODEL_PATH)
                if getattr(loaded_model, "n_features_in_", None) != len(FEATURES):
                    raise RuntimeError(f"Model expects {getattr(loaded_model, 'n_features_in_', 'unknown')} features; API supplies {len(FEATURES)}.")
                risk_model = loaded_model
                component_status["random_forest"] = {"ready": True, "error": None}
            except Exception as exc:
                component_status["random_forest"] = {"ready": False, "error": f"{type(exc).__name__}: {exc}"}

            try:
                initialisation_stage = "Loading ChromaDB collection and retrieval index"
                client = chromadb.PersistentClient(path=str(CHROMA_PATH))
                collection = client.get_collection(name=COLLECTION)
                stored = collection.get(include=["documents"])
                docs = [doc for doc in (stored.get("documents") or []) if doc]
                if not docs:
                    raise RuntimeError(f"ChromaDB collection '{COLLECTION}' is empty.")
                vectorizer = TfidfVectorizer(stop_words="english")
                matrix = vectorizer.fit_transform(docs)
                rag_documents, rag_vectorizer, rag_matrix, retriever = docs, vectorizer, matrix, collection
                component_status["chromadb"] = {"ready": True, "error": None, "document_count": len(docs)}
            except Exception as exc:
                component_status["chromadb"] = {"ready": False, "error": f"{type(exc).__name__}: {exc}"}

        try:
            initialisation_stage = "Initialising Gemini client"
            api_key = os.getenv("GOOGLE_API_KEY")
            if not api_key:
                raise RuntimeError("GOOGLE_API_KEY is missing from Render environment variables.")
            llm = ChatGoogleGenerativeAI(
                model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
                google_api_key=api_key, max_retries=2, timeout=90
            )
            component_status["gemini"] = {"ready": True, "error": None}
        except Exception as exc:
            component_status["gemini"] = {"ready": False, "error": f"{type(exc).__name__}: {exc}"}

        required = ("graph", "students", "random_forest", "chromadb", "gemini")
        failed = [name for name in required if not component_status[name]["ready"]]
        if failed:
            initialisation_status = "degraded"
            initialisation_error = "; ".join(
                f"{name}: {component_status[name]['error'] or 'not ready'}" for name in failed
            )
            initialisation_stage = "Unavailable components: " + ", ".join(failed)
        else:
            initialisation_status = "ready"
            initialisation_error = None
            initialisation_stage = "All four agents and their dependencies are ready"
    finally:
        init_lock.release()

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
        "components": component_status,
        "student_count": 0 if students is None else len(students),
        "error": initialisation_error,
        "stage": initialisation_stage,
        "model": os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    }

@app.get("/students")
def list_students():
    if not component_status["students"]["ready"]:
        raise HTTPException(503, detail={"message": "Student dataset is not ready.", "component": component_status["students"]})
    return {"students": students.student_id.astype(str).tolist()}

@app.post("/run")
def run_agents(request: RunRequest):
    required = ("graph", "students", "random_forest", "chromadb", "gemini")
    unavailable = {name: component_status[name] for name in required if not component_status[name]["ready"]}
    if unavailable:
        raise HTTPException(503, detail={"message": "Agent workflow is not ready; see unavailable components.", "components": unavailable, "stage": initialisation_stage})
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
        # Persistence is best-effort: a database schema mismatch must not discard
        # successful outputs from the four-agent graph.
        persistence = {"saved": False, "error": None}
        try:
            with sqlite3.connect(DB_PATH, timeout=10) as con:
                columns = {row[1] for row in con.execute("PRAGMA table_info(progress_log)")}
                if not columns:
                    raise RuntimeError("SQLite progress_log table is missing.")
                if {"student_id", "update_text"}.issubset(columns):
                    con.execute(
                        "INSERT INTO progress_log (student_id, update_text) VALUES (?, ?)",
                        (request.student_id, request.progress_update)
                    )
                else:
                    raise RuntimeError("progress_log schema does not contain student_id and update_text.")
            persistence["saved"] = True
        except Exception as persist_exc:
            persistence["error"] = f"{type(persist_exc).__name__}: {persist_exc}"
        return {
            "persistence": persistence,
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
