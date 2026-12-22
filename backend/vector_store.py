"""Persistent Chroma vectors; SQLite remains the source of truth for documents."""
import json
import os
import re
import time
import urllib.request
from functools import lru_cache
from .config import DATA_DIR
from .rag import chunks_for

def provider_config():
    from .db import row
    saved_provider=row("SELECT value FROM app_settings WHERE key='embedding_provider'")
    provider=(saved_provider["value"] if saved_provider else os.getenv("EMBEDDING_PROVIDER", "ollama")).lower()
    saved_model=row("SELECT value FROM app_settings WHERE key='embedding_model'")
    if provider=="ollama":
        return provider,saved_model["value"] if saved_model else os.getenv("OLLAMA_EMBEDDING_MODEL","nomic-embed-text"),None
    if provider=="openai":
        return provider,os.getenv("OPENAI_EMBEDDING_MODEL","text-embedding-3-small"),os.getenv("OPENAI_API_KEY","")
    if provider=="gemini":
        return provider,os.getenv("GEMINI_EMBEDDING_MODEL","gemini-embedding-001"),os.getenv("GEMINI_API_KEY","")
    return provider,"",None

def embed_texts(texts):
    provider,model,key=provider_config()
    if provider=="ollama":
        from .ollama_client import embed_texts as ollama_embed
        return ollama_embed(texts)
    if not key: raise RuntimeError(f"{provider} embedding key is not configured")
    if provider=="openai":
        request=urllib.request.Request("https://api.openai.com/v1/embeddings",data=json.dumps({"model":model,"input":texts}).encode(),headers={"Authorization":"Bearer "+key,"Content-Type":"application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request,timeout=20) as response: data=json.loads(response.read())
                return [item["embedding"] for item in sorted(data["data"],key=lambda x:x["index"])]
            except Exception:
                if attempt==2: raise
                time.sleep(.4*(attempt+1))
    if provider=="gemini":
        vectors=[]
        for text in texts:
            url=f"https://generativelanguage.googleapis.com/v1beta/models/{model}:embedContent?key={key}"
            payload={"model":f"models/{model}","content":{"parts":[{"text":text}]}}
            request=urllib.request.Request(url,data=json.dumps(payload).encode(),headers={"Content-Type":"application/json"})
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(request,timeout=20) as response: data=json.loads(response.read())
                    vectors.append(data["embedding"]["values"]);break
                except Exception:
                    if attempt==2: raise
                    time.sleep(.4*(attempt+1))
        return vectors
    raise RuntimeError("EMBEDDING_PROVIDER must be openai or gemini")

@lru_cache(maxsize=1)
def client():
    import chromadb
    return chromadb.PersistentClient(path=os.getenv("CHROMA_PATH",str(DATA_DIR/"chroma")))

def collection():
    provider,model,_=provider_config()
    suffix=re.sub(r"[^a-z0-9]","",f"{provider}{model.lower()}")[:48] or "unset"
    return client().get_or_create_collection(name=f"hrpolicy{suffix}",metadata={"hnsw:space":"cosine"})

def index_document(document_id,name,content,uploaded_at=None):
    from datetime import datetime,timezone
    chunks=chunks_for(content)
    col=collection()
    ids=[f"{document_id}:{i}" for i in range(len(chunks))]
    existing=col.get(where={"document_id":document_id},include=["metadatas","documents"])
    if chunks and existing["ids"]==ids and existing["documents"]==[x["text"] for x in chunks]:
        return len(chunks)
    # Do all external embedding work before mutating existing vectors so a
    # transient provider failure never destroys a working index.
    vectors=embed_texts([x["text"] for x in chunks]) if chunks else []
    if chunks:
        old_ids=existing["ids"]
        timestamp=uploaded_at or datetime.now(timezone.utc).isoformat()
        col.upsert(ids=ids,documents=[x["text"] for x in chunks],embeddings=vectors,metadatas=[{"document_id":document_id,"document":name,"document_name":name,"page":x["section"],"page_number":int(re.search(r"\d+",x["section"]).group()) if re.search(r"\d+",x["section"]) else 0,"chunk":i,"chunk_id":ids[i],"chunk_index":i,"original_text":x["text"],"upload_timestamp":timestamp} for i,x in enumerate(chunks)])
        stale=[ident for ident in old_ids if ident not in ids]
        if stale: col.delete(ids=stale)
    else:
        col.delete(where={"document_id":document_id})
    return len(chunks)

def delete_document(document_id):
    for col in client().list_collections():
        name=col.name if hasattr(col,"name") else col
        client().get_collection(name).delete(where={"document_id":document_id})

def query(question,limit=4,document_ids=None):
    provider,_,key=provider_config()
    if provider!="ollama" and not key:return []
    col=collection()
    if not col.count():return []
    vector=embed_texts([question])[0]
    options={"query_embeddings":[vector],"n_results":min(max(1,limit),col.count()),"include":["documents","metadatas","distances"]}
    if document_ids: options["where"]={"document_id":{"$in":list(document_ids)}}
    result=col.query(**options)
    from .provider_config import get_llm_config
    settings=get_llm_config()
    threshold=float(settings.get("similarity_threshold",os.getenv("SEMANTIC_MIN_RELEVANCE","0.28")));found=[]
    for text,meta,distance in zip(result["documents"][0],result["metadatas"][0],result["distances"][0]):
        relevance=max(0.0,1.0-float(distance))
        if relevance>=threshold:found.append({"document":meta.get("document_name",meta["document"]),"document_id":meta["document_id"],"section":meta["page"],"page_number":meta.get("page_number"),"text":text,"score":relevance,"retrieval":"chroma_cosine"})
    return found

def status():
    try:
        col=collection();provider,model,key=provider_config()
        configured=bool(key)
        reachable=None
        if provider=="ollama":
            from .ollama_client import health
            ollama=health()
            reachable=ollama["reachable"]
            configured=bool(ollama["embedding_model_available"])
        return {"connected":True,"collection":col.name,"chunks":col.count(),"embedding_provider":provider,"embedding_model":model or None,"embedding_configured":configured,"provider_reachable":reachable}
    except Exception as exc:return {"connected":False,"collection":None,"chunks":0,"embedding_configured":False,"error":type(exc).__name__}
