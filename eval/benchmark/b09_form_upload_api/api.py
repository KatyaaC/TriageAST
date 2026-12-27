from fastapi import FastAPI, Form

app = FastAPI()


@app.post("/signup")
def signup(email: str = Form(...), name: str = Form(...)):
    return {"email": email, "name": name}
