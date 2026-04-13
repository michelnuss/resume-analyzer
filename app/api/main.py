"""FastAPI application — standalone (no platform_sdk required)."""

from pathlib import Path

import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

_env_file = Path(__file__).resolve().parent.parent.parent / ".env"
if _env_file.exists():
    load_dotenv(_env_file)

from api.streamlit_routes import router as api_router

app = FastAPI(title="Resume Analyzer API", version="1.0.0")


@app.get("/")
async def root() -> RedirectResponse:
    """Send browser to Swagger UI (Try it out / Execute) at /docs."""
    return RedirectResponse(url="/docs", status_code=307)


app.include_router(api_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if __name__ == "__main__":
    uvicorn.run(app, port=8000, log_level="debug")
