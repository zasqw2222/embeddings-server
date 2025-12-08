from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Union
from sentence_transformers import SentenceTransformer
import torch

# 加载本地 BGE 模型（首次运行会自动下载，也可以指定本地路径）
MODEL_PATH = "E:/modelscope/models/BAAI/bge-large-zh-v15"  
model = SentenceTransformer(MODEL_PATH, device="cuda" if torch.cuda.is_available() else "cpu")
model.eval()

app = FastAPI(title="Local BGE Embedding API", version="0.1.0")

class EmbeddingRequest(BaseModel):
    input: Union[str, List[str]]
    model: str = "bge-large-zh-v15" 

class EmbeddingObject(BaseModel):
    object: str = "embedding"
    embedding: List[float]
    index: int

class EmbeddingResponse(BaseModel):
    object: str = "list"
    data: List[EmbeddingObject]
    model: str = "bge-large-zh-v15"
    usage: dict = {"prompt_tokens": 0, "total_tokens": 0}

@app.post("/v1/embeddings", response_model=EmbeddingResponse)
async def create_embedding(request: EmbeddingRequest):
    inputs = request.input
    if isinstance(inputs, str):
        inputs = [inputs]

    try:
        embeddings = model.encode(inputs, normalize_embeddings=True)
        if isinstance(embeddings, torch.Tensor):
            embeddings = embeddings.cpu().numpy()

        data = [
            EmbeddingObject(
                embedding=emb.tolist(),
                index=i
            )
            for i, emb in enumerate(embeddings)
        ]
        return EmbeddingResponse(data=data, model=request.model)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Embedding failed: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9002)