import os
import time
import shutil
from contextlib import asynccontextmanager
from typing import List, Optional, Dict, Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from search_engine import AICSearchEngine
from pack_submission import (
    save_query_csv,
    package_submission_zip,
    clear_submissions,
    SUBMISSION_DIR,
    ZIP_OUTPUT_PATH,
    create_submission_folder,
)

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(PROJECT_DIR, "static")
KEYFRAMES_DIR = os.path.expanduser("~/Downloads/keyframes")

engine = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = AICSearchEngine()
    yield


app = FastAPI(
    title="AIC Video Search API",
    version="1.0.0",
    lifespan=lifespan
)

if os.path.exists(KEYFRAMES_DIR):
    app.mount("/keyframes", StaticFiles(directory=KEYFRAMES_DIR), name="keyframes")


class KISRequest(BaseModel):
    query: str
    top_k: Optional[int] = 100
    filter_author: Optional[str] = None


class TRAKERequest(BaseModel):
    events: List[str]
    top_k: Optional[int] = 100


class QARequest(BaseModel):
    query: str
    question: Optional[str] = ""
    answer: Optional[str] = ""
    top_k: Optional[int] = 100


class SaveSubmissionRequest(BaseModel):
    query_id: str
    query_type: str
    results: List[Dict[str, Any]]


class ExportRequest(BaseModel):
    query_type: str
    results: List[Dict[str, Any]]


class EvalRequest(BaseModel):
    query_type: str
    submissions: List[Dict[str, Any]]
    ground_truth: Dict[str, Any]


@app.get("/", response_class=HTMLResponse)
def read_root():
    index_path = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return "<h3>AIC Video Search Engine</h3>"


@app.post("/api/search/kis")
def search_kis(req: KISRequest):
    if not req.query or not req.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    return engine.search_textual_kis(req.query, top_k=req.top_k, filter_author=req.filter_author)


@app.post("/api/search/trake")
def search_trake(req: TRAKERequest):
    if not req.events:
        raise HTTPException(status_code=400, detail="Event list cannot be empty")
    return engine.search_trake(req.events, top_k=req.top_k)


@app.post("/api/search/qa")
def search_qa(req: QARequest):
    if not req.query and not req.question:
        raise HTTPException(status_code=400, detail="Query or question must be provided")
    return engine.search_qa(req.query, question=req.question, answer=req.answer, top_k=req.top_k)


@app.post("/api/export/submission")
def export_submission(req: ExportRequest):
    csv_content = AICSearchEngine.format_submission_csv(req.results, query_type=req.query_type)
    return {"query_type": req.query_type, "count": len(req.results[:100]), "csv": csv_content}


@app.post("/api/submission/save")
def save_submission(req: SaveSubmissionRequest):
    csv_content = AICSearchEngine.format_submission_csv(req.results, query_type=req.query_type)
    file_path = save_query_csv(req.query_id, csv_content)
    return {"status": "ok", "filename": os.path.basename(file_path), "path": file_path}


@app.get("/api/submission/list")
def list_submissions():
    create_submission_folder()
    files = []
    if os.path.exists(SUBMISSION_DIR):
        for fname in sorted(os.listdir(SUBMISSION_DIR)):
            if fname.endswith(".csv"):
                fpath = os.path.join(SUBMISSION_DIR, fname)
                files.append({
                    "name": fname,
                    "size_bytes": os.path.getsize(fpath),
                    "modified": time.ctime(os.path.getmtime(fpath))
                })
    return {"count": len(files), "files": files}


@app.get("/api/submission/download-zip")
def download_submission_zip():
    zip_path = package_submission_zip()
    if not os.path.exists(zip_path):
        raise HTTPException(status_code=500, detail="Failed to create zip file")
    return FileResponse(zip_path, filename="submission.zip", media_type="application/zip")


@app.post("/api/submission/clear")
def clear_submission_folder():
    clear_submissions()
    return {"status": "ok", "message": "Cleared submission folder"}


@app.post("/api/evaluate")
def evaluate_submission(req: EvalRequest):
    return engine.calculate_final_score(req.submissions, req.ground_truth, req.query_type)


@app.get("/api/video/{video_id}")
def get_video(video_id: str):
    if video_id not in engine.video_summary:
        raise HTTPException(status_code=404, detail="Video not found")
    return {"video_id": video_id, "summary": engine.video_summary[video_id]}


@app.get("/api/stats")
def get_stats():
    return {
        "total_videos": len(engine.video_summary),
        "total_keyframes": engine.features_matrix.shape[0],
        "feature_dim": engine.features_matrix.shape[1],
        "device": str(engine.device),
        "batch": "AIC Preliminaries Batch 1"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)

