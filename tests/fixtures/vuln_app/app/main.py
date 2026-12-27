from fastapi import FastAPI

from app import legacy  # noqa: F401  (imported, never used)
from app.services import ConfigService

app = FastAPI()


@app.post("/config")
def upload_config(body: str):
    svc = ConfigService()
    return svc.parse(body)


@app.get("/health")
def health():
    return {"ok": True}
