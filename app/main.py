from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.agent import run_research
from app.config import get_pinecone_index, settings

app = FastAPI(title="LangGraph Research Agent", version="1.0.0")


class ResearchRequest(BaseModel):
    query: str = Field(..., min_length=1)


class ResearchResponse(BaseModel):
    report: Dict[str, Any]
    formatted_report: str
    tools_used: List[str]


@app.get("/health")
def health() -> Dict[str, str]:
    stats = get_pinecone_index().describe_index_stats()
    return {
        "status": "ok",
        "index": settings.pinecone_index_name,
        "vectors": str(stats.get("total_vector_count", 0)),
    }


@app.post("/research", response_model=ResearchResponse)
def research(payload: ResearchRequest) -> ResearchResponse:
    try:
        output = run_research(payload.query)
        return ResearchResponse(**output)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
