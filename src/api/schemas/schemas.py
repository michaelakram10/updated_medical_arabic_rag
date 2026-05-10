from pydantic import BaseModel
from typing import List, Optional


class AskRequest(BaseModel):
    question: str
    category: Optional[str] = None
    top_k: int = 3
    user_id: str                       


class SourceResponse(BaseModel):
    sourceQuestion: str
    sourceAnswer: str
    sourceCategory: str
    rerankScore: float


class AskResponse(BaseModel):
    answer: str
    category: Optional[str]
    sources: List[SourceResponse]


class CategoryResponse(BaseModel):
    id: str
    nameAr: str


class TranscribeResponse(BaseModel):
    text: str
    user_id: Optional[str] = None