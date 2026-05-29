from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from app.agent import agent_executor


app = FastAPI(title="Le Agent")

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    response: str

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    try:
        result = agent_executor.invoke({"input": request.query})
        return QueryResponse(response=result["output"])
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
