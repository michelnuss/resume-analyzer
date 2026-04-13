"""FastAPI app: optional SDK ``create_app`` when available, else compatible ``POST /run``.

If ``platform-sdk`` is installed, use its ``create_app`` helper. Otherwise build
a minimal FastAPI app with the same ``POST /run`` JSON contract and the same
``/api/*`` routes as ``api.main``.
"""

from pathlib import Path

import uvicorn
from dotenv import load_dotenv

_env_file = Path(__file__).resolve().parent.parent.parent / ".env"
if _env_file.exists():
    load_dotenv(_env_file)

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from api.streamlit_routes import router as api_router

try:
    from platform_sdk import create_app, generate_manifest

    from api.res_app import ResumeAnalyzerApp

    _sdk = ResumeAnalyzerApp()
    _HAS_PLATFORM_SDK = True
    app = create_app(_sdk, None)
except ImportError:
    _HAS_PLATFORM_SDK = False
    from api.res_app import execute_sdk_run

    app = FastAPI(title="Resume Analyzer API (SDK-compatible)", version="1.0.0")

    @app.post("/run")
    async def run_without_platform_sdk(payload: dict) -> dict:
        """Same JSON as Platform SDK ``POST /run`` (``inputs.file`` + ``inputs.request``)."""
        inputs = payload.get("inputs") or {}
        inp_file = inputs.get("file")
        inp_request = inputs.get("request") or {}
        try:
            inner = execute_sdk_run(inp_file, inp_request)
            return {"status": "success", "outputs": inner}
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e)) from e


app.include_router(api_router)


@app.get("/")
async def root() -> RedirectResponse:
    return RedirectResponse(url="/docs", status_code=307)


app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


if __name__ == "__main__":
    if _HAS_PLATFORM_SDK:
        print(generate_manifest(_sdk).model_dump_json(indent=2))  # noqa: T201
    uvicorn.run(app, port=8000, log_level="debug")
