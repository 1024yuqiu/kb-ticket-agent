# 本文件是跑在 Google Colab 里的 bge-m3 嵌入服务（FastAPI，形状兼容 OpenAI /v1/embeddings）。
# 用法：在 Colab 装 sentence-transformers、fastapi、uvicorn，设置环境变量 EMBED_TOKEN，
# 运行本服务后用 cloudflared 把 8000 端口映射为公网地址。请求需带 Authorization: Bearer <EMBED_TOKEN>，
# 未设置 EMBED_TOKEN 时不做校验。Colab 运行时是临时的，关掉即失效，地址每次都会变。
import os
from fastapi import FastAPI, Request, HTTPException
from sentence_transformers import SentenceTransformer

TOKEN = os.environ.get("EMBED_TOKEN", "")
model = SentenceTransformer("BAAI/bge-m3")
app = FastAPI()


@app.get("/healthz")
def health():
    return {"ok": True, "model": "BAAI/bge-m3",
            "dim": model.get_sentence_embedding_dimension()}


@app.post("/v1/embeddings")
async def embeddings(req: Request):
    if TOKEN and req.headers.get("authorization") != "Bearer " + TOKEN:
        raise HTTPException(401, "bad token")
    body = await req.json()
    inp = body.get("input", "")
    texts = inp if isinstance(inp, list) else [inp]
    vecs = model.encode(texts, normalize_embeddings=True).tolist()
    return {"object": "list",
            "data": [{"object": "embedding", "index": i, "embedding": v}
                     for i, v in enumerate(vecs)],
            "model": body.get("model", "bge-m3"),
            "usage": {"prompt_tokens": 0, "total_tokens": 0}}
