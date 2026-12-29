
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routes import router

app = FastAPI(title="Enterprise AI Knowledge Assistant",
              description="Enterprise document search using Hybrid RAG",version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

app.include_router(router,prefix="/api",tags=["Knowledge Assistant"])


@app.get("/")
def home():
    return {
        "message": "Enterprise AI Knowledge Assistant is running",
        "docs": "/docs"
    }
