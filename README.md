# AI Student Performance & Study Planning System

Static GitHub Pages interface for the multi-agent student planner.

## Four agent panels

1. **Performance Analysis** — Random Forest risk probability and Gemini explanation.
2. **Study Planning** — personalised seven-day plan.
3. **Learning Support (RAG)** — retrieved ChromaDB context and Gemini answer.
4. **Progress Monitoring** — review of progress against the plan.

The dashboard also displays the student profile, risk estimate, complete agent outputs, and a workflow execution trace.

## GitHub Pages

In repository **Settings → Pages**, choose **Deploy from a branch**, select **main** and **/(root)**, then save.

The site will be available at:

https://venkatachandrasekharsaladi.github.io/AIStudent_Planner/

## Important architecture boundary

GitHub Pages hosts static HTML/CSS/JavaScript only. It does not run Python, LangGraph, scikit-learn, ChromaDB or Gemini. The real workflow must be exposed by a separate Python API service. This repository contains the front-end only; it does not alter the original notebook or backend.

In the dashboard, set the **LangGraph backend URL** to your API endpoint. The browser sends a POST JSON request:

```json
{
  "student_id": "S0001",
  "question": "How can I catch up without burning out?",
  "progress_update": "I completed two revision tasks this week.",
  "available_hours_per_week": 10
}
```

Expected response fields (the dashboard accepts these names and a few aliases):

```json
{
  "student_profile": {
    "previous_grade": 68,
    "attendance": 92,
    "study_hours_per_week": 10
  },
  "risk_probability": 0.23,
  "performance_report": "…",
  "study_plan": "…",
  "retrieved_context": "…",
  "learning_answer": "…",
  "monitoring_report": "…"
}
```

The response should be the final state returned from the LangGraph invocation. Adapt the API response mapping to your existing graph's state keys without modifying the underlying agents. The API must enable CORS for the Pages origin. Keep Gemini credentials on the backend; never add them to this static repository.

## Current state

The interface is a standalone static dashboard. Until a backend URL is configured, its panels intentionally remain empty rather than showing fabricated agent results.
