import re
from pypdf import PdfReader

SENSITIVE = re.compile(r"\b(disability|medical diagnosis|harass\w*|discriminat\w*|pregnan\w*|terminat\w*|firing|accommodation|grievance|retaliat\w*|mental health|lawsuit)\b", re.I)
STOP = set("a an the is are was were be been being what how when where which who why can could do does did i we me my our you your for of to in on at by from with about and or this that it have has had should would please tell give policy company".split())

def extract_pdf(data: bytes):
    import io
    reader = PdfReader(io.BytesIO(data), strict=False)
    pages = [p.extract_text() or "" for p in reader.pages]
    text = "\n".join(f"[Page {i+1}]\n{t}" for i,t in enumerate(pages)).strip()
    if not text:
        raise ValueError("This PDF has no extractable text. Try an OCR-readable PDF.")
    return text, len(pages)

def chunks_for(text, size=900, overlap=120):
    # Keep page boundaries for auditable citations.
    parts = re.split(r"(?=\[Page \d+\])", text)
    chunks = []
    for part in parts:
        part = re.sub(r"\s+", " ", part).strip()
        if not part: continue
        page = re.search(r"\[Page (\d+)\]", part)
        label = f"Page {page.group(1)}" if page else "Document"
        body = re.sub(r"^\[Page \d+\]\s*", "", part)
        sentences = re.split(r"(?<=[.!?])\s+", body)
        current = ""
        for sentence in sentences:
            if len(current) + len(sentence) > size and current:
                chunks.append({"text": current.strip(), "section": label})
                current = current[-overlap:] + " " + sentence
            else: current += " " + sentence
        if current.strip(): chunks.append({"text": current.strip(), "section": label})
    return chunks

def retrieve(question, documents, limit=4):
    # Use persistent semantic vectors when available; retain lexical retrieval as an
    # explicit offline fallback rather than labeling it as semantic.
    try:
        from .vector_store import query
        allowed={d.get("id") for d in documents if d.get("id")}
        semantic=[s for s in query(question,limit,allowed) if s.get("document_id") in allowed]
        if semantic: return semantic
    except Exception:
        pass
    terms = [t for t in re.findall(r"[a-z0-9]+", question.lower()) if len(t) > 2 and t not in STOP]
    found = []
    for doc in documents:
        for chunk in chunks_for(doc["content"]):
            words = re.findall(r"[a-z0-9]+", chunk["text"].lower())
            if not words: continue
            counts = {term: words.count(term) for term in set(terms)}
            exact = sum(min(2, v) for v in counts.values())
            coverage = sum(1 for term,v in counts.items() if v > 0) / max(1,len(set(terms)))
            score = exact / (len(words) ** 0.45) * (0.7 + coverage)
            if score > 0.045:
                found.append({"document":doc["name"],"document_id":doc.get("id"),"section":chunk["section"],"text":chunk["text"],"score":score,"retrieval":"lexical_fallback"})
    found.sort(key=lambda x:x["score"], reverse=True)
    return found[:limit]
