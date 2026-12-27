from fastapi import FastAPI
from jinja2.sandbox import SandboxedEnvironment
from pydantic import BaseModel

app = FastAPI()
SANDBOX = SandboxedEnvironment()


class Preview(BaseModel):
    template: str
    context: dict = {}


@app.post("/preview")
def preview(req: Preview):
    # users author their own email templates; rendered in the sandbox
    return {"html": SANDBOX.from_string(req.template).render(**req.context)}
