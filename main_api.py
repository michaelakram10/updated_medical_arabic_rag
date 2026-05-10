import sys
import os

# Ensure project root is in path
sys.path.append(os.getcwd())

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from src.api.routes.routes import router

app = FastAPI(
    title="Medical Arabic RAG API",
    description="AI-powered Medical Question-Answering Engine for Spring Boot Backend",
    version="1.0.0"
)

# CORS to allow Spring Boot
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routes
app.include_router(router, prefix="/api")

@app.get("/")
async def root():
    return {"status": "Online", "message": "Medical Arabic RAG Engine running on port 8000"}

if __name__ == "__main__":
    import uvicorn
    print("Starting Medical RAG API on http://0.0.0.0:8000...")
    uvicorn.run(app, host="0.0.0.0", port=8000)