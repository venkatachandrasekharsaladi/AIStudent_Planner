"""HTTP adapter for the existing AI Student Planner LangGraph workflow.

This service expects the existing notebook artefacts:
  student_data.csv, risk_model.joblib, chroma_db/
It recreates the same four-node graph using the same agent responsibilities.
No Gemini key is stored in the repository; configure GOOGLE_API_KEY on the host.
"""
from __future__ import annotations

import os
import json
from pathlib import Path
from typing import TypedDict, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_chroma import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langgraph.graph import StateGraph, START, END

BASE_DIR = Path(os.getenv("PLANNER_DATA_DIR", Path(__file__).resolve().parent / "data"))
STUDENTS_PATH = BASE_DIR / "student_data.csv"
MODEL_PATH = BASE_DIR / "risk_model.joblib"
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
    available_hours_per_week: int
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

app = FastAPI(title="AI Student Planner API", version="1.0.0")
allowed_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "https://venkatachandrasekharsaladi.github.io,http://localhost:8501"
).split(",")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[x.strip() for x in allowed_origins if x.strip()],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

students = None
risk_model = None
retriever = None
llm = None
student_graph = None
initialisation_error = None

def stringify(content):
    if isinstance(content, list):
        return "\n".join(
            str(x.get("text", x)) if isinstance(x, dict) else str(x)
            for x in content
        )
    return str(content)

def gemini(prompt: str) -> str:
    return stringify(llm.invoke(prompt).content)

def rag_search(query: str) -> str:
    docs = retriever.invoke(query)
    return "\n\n".join(d.page_content for d in docs)

def profile_for(student_id: str) -> dict:
    row = students.loc[students.student_id == student_id]
    if row.empty:
        raise ValueError(f"Unknown student ID: {student_id}")
    return row.iloc[0].to_dict()

def performance_agent(state: StudentState):
    p = state["student_profile"]
    row = pd.DataFrame([{k: p[k] for k in FEATURES}])
    prob = float(risk_model.predict_proba(row)[0][1])
    report = gemini(
        f"""Analyse this student profile: {json.dumps(p, default=str)}
Random Forest risk probability: {prob:.2f}
Identify strengths, concerns and practical next steps. Explain that this is a model estimate,
not a diagnosis or certainty."""
    )
    return {"risk_probability": prob, "performance_report": report}

def planning_agent(state: StudentState):
    p = dict(state["student_profile"])
    if state.get("available_hours_per_week") is not None:
        p["available_hours_per_week"] = state["available_hours_per_week"]
    plan = gemini(
        f"""Create a realistic 7-day study plan.
Student data: {json.dumps(p, default=str)}
Performance analysis: {state.get('performance_report', '')}
Respect available_hours_per_week; prioritise imminent deadlines and learning gaps;
include short actionable tasks, breaks and buffer time. Do not invent assignment names
or exam dates that are not in the data."""
    )
    return {"study_plan": plan}

def learning_agent(state: StudentState):
    q = state.get("question", "How can I improve my study routine?")
    context = rag_search(q)
    answer = gemini(
        f"""Answer using this retrieved learning material:
{context}
Student question: {q}
If the material does not contain the answer, say so and label any general guidance.
Be supportive and actionable."""
    )
    return {"retrieved_context": context, "learning_answer": answer}

def monitoring_agent(state: StudentState):
    report = gemini(
        f"""Review progress update: {state.get('progress_update', 'No update supplied')}
Previous study plan: {state.get('study_plan', 'No plan supplied')}
Performance analysis: {state.get('performance_report', '')}
Summarise completed and outstanding work and recommend adjustments.
If information is missing, ask for it instead of inventing details."""
    )
    return {"monitoring_report": report}

def initialise():
    global students, risk_model, retriever, llm, student_graph, initialisation_error
    try:
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise RuntimeError("GOOGLE_API_KEY is not configured on the backend host.")
        missing = [str(p) for p in [STUDENTS_PATH, MODEL_PATH, CHROMA_PATH] if not p.exists()]
        if missing:
            raise RuntimeError("Missing project artefacts: " + ", ".join(missing))
        students = pd.read_csv(STUDENTS_PATH)
        risk_model = joblib.load(MODEL_PATH)
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = Chroma(
            persist_directory=str(CHROMA_PATH),
            collection_name=COLLECTION,
            embedding_function=embeddings
        )
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        llm = ChatGoogleGenerativeAI(
            model=os.getenv("GEMINI_MODEL", "gemini-3.6-flash"),
            google_api_key=api_key,
            max_retries=3,
            timeout=120
        )
        builder = StateGraph(StudentState)
        builder.add_node("performance", performance_agent)
        builder.add_node("planning", planning_agent)
        builder.add_node("learning", learning_agent)
        builder.add_node("monitoring", monitoring_agent)
        builder.add_edge(START, "performance")
        builder.add_edge("performance", "planning")
        builder.add_edge("planning", "learning")
        builder.add_edge("learning", "monitoring")
        builder.add_edge("monitoring", END)
        student_graph = builder.compile()
        initialisation_error = None
    except Exception as exc:
        initialisation_error = str(exc)

@app.on_event("startup")
def on_startup():
    initialise()

@app.get("/health")
def health():
    return {
        "status": "ok" if student_graph is not None else "not_ready",
        "graph_ready": student_graph is not None,
        "error": initialisation_error
    }

@app.get("/students")
def list_students():
    if students is None:
        raise HTTPException(503, detail=initialisation_error or "Backend not initialised")
    return {"students": students.student_id.astype(str).tolist()}

@app.post("/run")
def run_agents(request: RunRequest):
    if student_graph is None:
        raise HTTPException(503, detail=initialisation_error or "Backend not initialised")
    try:
        profile = profile_for(request.student_id)
        output = student_graph.invoke({
            "student_id": request.student_id,
            "student_profile": profile,
            "question": request.question,
            "progress_update": request.progress_update,
            "available_hours_per_week": request.available_hours_per_week,
        })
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
                "monitoring": bool(output.get("monitoring_report")),
            }
        }
    except ValueError as exc:
        raise HTTPException(404, detail=str(exc))
    except Exception as exc:
        raise HTTPException(500, detail=f"Agent workflow failed: {exc}")
