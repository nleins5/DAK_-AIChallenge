import os
import json
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

from search_engine import AICSearchEngine

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(PROJECT_DIR, "static")
DATA_DIR = os.path.join(PROJECT_DIR, "data")
KEYFRAMES_DIR = "/Users/lananh/Downloads/keyframes"

os.makedirs(STATIC_DIR, exist_ok=True)

app = FastAPI(title="AIC 2026 Video Retrieval System", version="1.0.0")

# Mount keyframes directory to serve keyframe images directly
if os.path.exists(KEYFRAMES_DIR):
    app.mount("/keyframes", StaticFiles(directory=KEYFRAMES_DIR), name="keyframes")

engine = None

@app.on_event("startup")
def startup_event():
    global engine
    engine = AICSearchEngine()

class KISQueryRequest(BaseModel):
    query: str
    top_k: Optional[int] = 100
    filter_author: Optional[str] = None

class QAQueryRequest(BaseModel):
    query: str
    question: str
    top_k: Optional[int] = 100

class TRAKEQueryRequest(BaseModel):
    events: List[str]
    top_k: Optional[int] = 100

class EvalRequest(BaseModel):
    query_type: str # 'textual_kis', 'qa', 'trake'
    submissions: List[Dict[str, Any]]
    ground_truth: Dict[str, Any]

@app.get("/", response_class=HTMLResponse)
def read_root():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return "<h1>AIC 2026 Video Retrieval System API is Running!</h1>"

@app.post("/api/search/kis")
def search_kis(req: KISQueryRequest):
    if not req.query.strip():
        raise HTTPException(status_code=400, detail="Query string cannot be empty")
    return engine.search_textual_kis(req.query, top_k=req.top_k, filter_author=req.filter_author)

@app.post("/api/search/trake")
def search_trake(req: TRAKEQueryRequest):
    if not req.events or len(req.events) == 0:
        raise HTTPException(status_code=400, detail="Event descriptions list cannot be empty")
    return engine.search_trake(req.events, top_k=req.top_k)

@app.post("/api/evaluate")
def evaluate_submission(req: EvalRequest):
    eval_res = engine.calculate_final_score(req.submissions, req.ground_truth, req.query_type)
    return eval_res

@app.get("/api/video/{video_id}")
def get_video_info(video_id: str):
    if video_id not in engine.video_summary:
        raise HTTPException(status_code=404, detail=f"Video ID '{video_id}' not found")
    summary = engine.video_summary[video_id]
    return {
        "video_id": video_id,
        "summary": summary
    }

@app.get("/api/stats")
def get_stats():
    return {
        "total_videos": len(engine.video_summary),
        "total_keyframes": engine.features_matrix.shape[0],
        "feature_dim": engine.features_matrix.shape[1],
        "device": str(engine.device),
        "batch": "AIC 2026 Preliminaries Batch 1 (873 videos)"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
