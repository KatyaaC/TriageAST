from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI()


class Item(BaseModel):
    name: str
    qty: int


@app.post("/items")
def create(item: Item):
    return item
