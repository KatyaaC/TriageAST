import yaml
from fastapi import FastAPI, Request

app = FastAPI()


@app.post("/config")
async def upload_config(request: Request):
    body = await request.body()
    return parse_config(body)


def parse_config(raw: bytes):
    return yaml.full_load(raw)
