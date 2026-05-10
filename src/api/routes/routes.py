from fastapi import APIRouter, HTTPException
from typing import List
from uuid import UUID
import pandas as pd

from src.api.schemas.schemas import AskRequest, AskResponse, SourceResponse, CategoryResponse
from src.utils.config import Config
from src.memory.memory_manager import memory_store

router = APIRouter()


def get_retriever():
    if not hasattr(get_retriever, "_instance"):
        from src.retrieval.retriever import MedicalRetriever
        get_retriever._instance = MedicalRetriever()
    return get_retriever._instance


def get_generator():
    if not hasattr(get_generator, "_instance"):
        from src.generation.generator import MedicalGenerator
        get_generator._instance = MedicalGenerator()
    return get_generator._instance


@router.get("/categories", response_model=List[CategoryResponse])
async def get_categories():
    """Returns all medical specialties stored in the dataset."""
    try:
        df = pd.read_excel(Config.TRAIN_DATA_PATH)
        categories = df['category'].unique().tolist()

        responses = []
        for cat in categories:
            if cat:
                responses.append(CategoryResponse(
                    id=str(len(responses) + 1),
                    nameAr=cat
                ))
        return responses
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error fetching categories: {str(e)}")


@router.post("/ask", response_model=AskResponse)
async def ask_question(request: AskRequest):
    """Processes a medical question and returns the AI answer with sources."""
    try:
        retriever = get_retriever()
        generator = get_generator()

        # ── Memory ──────────────────────────────────────────────────────────
        user_uuid = UUID(str(request.user_id))          # tolerates str or UUID input
        memory    = memory_store.get_or_create(user_uuid)
        history   = memory.get_context_string()          # injected into the prompt
        # ────────────────────────────────────────────────────────────────────

        # Retrieval
        if request.category and request.category.strip():
            docs = retriever.retrieve_with_filter(
                query=request.question,
                category=request.category,
                k=request.top_k,
            )
        else:
            k    = max(request.top_k, 3)
            docs = retriever.retrieve(query=request.question, k=k)

        if not docs:
            docs = retriever.retrieve(query=request.question, k=3)

        if not docs:
            no_answer = "عذراً، لم أجد معلومات كافية للإجابة على هذا السؤال. يرجى تجربة سؤال مختلف أو تحديد فئة طبية."
            memory.add_turn(request.question, no_answer)   # still track the turn
            return AskResponse(answer=no_answer, category="General", sources=[])

        # Generation — pass history so the generator can prepend it to the prompt
        answer = generator.generate_answer(
            query=request.question,
            retrieved_docs=docs,
            memory_context=history,
        )

        # Persist this turn AFTER generation
        memory.add_turn(request.question, answer)

        # Format sources
        sources = [
            SourceResponse(
                sourceQuestion=doc['metadata'].get('q_body_clean', 'N/A'),
                sourceAnswer=doc['content'],
                sourceCategory=doc['metadata'].get('category', 'General'),
                rerankScore=doc.get('score', 0.0),
            )
            for doc in docs
        ]

        category = (
            request.category
            if request.category
            else docs[0]['metadata'].get('category', 'General')
        )

        return AskResponse(answer=answer, category=category, sources=sources)

    except ValueError as e:
        # UUID(str) will raise ValueError for malformed IDs
        raise HTTPException(status_code=422, detail=f"Invalid user_id format: {e}")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Processing error: {str(e)}")


@router.delete("/session/{user_id}")
async def clear_session(user_id: UUID):
    """Clears the conversation history for the given user."""
    memory_store.delete(user_id)
    return {"status": "cleared", "user_id": str(user_id)}