import json, logging, math, os, re, time, uuid
from datetime import date, datetime, timedelta
from pathlib import Path
from fastapi import FastAPI, File, HTTPException, UploadFile, Request, Response, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .config import MAX_UPLOAD_MB, UPLOAD_DIR, ROOT
from .db import connect, init_db, now, row, rows
from .rag import extract_pdf, chunks_for
from .assistant import answer as answer_question
from .evaluation import SCENARIOS, task_metrics, hallucination_rate, cost_per_task, chained_reliability
from .auth import SESSION_COOKIE, auth_enabled, current_user, hash_password, make_session, read_session, require_roles, verify_password, ROLES
from .provider_config import get_llm_config, save_llm_config, check_provider_health

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("hr-agent")
app = FastAPI(title="AI HR Policy Assistant", version="1.0.0", description="Local-first, source-grounded HR policy assistant and evaluation platform")
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"], allow_methods=["*"], allow_headers=["*"])

class ChatInput(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
    conversation_id: str | None = None
class EvalInput(BaseModel):
    name: str = "Policy smoke evaluation"
    questions: list[str] | None = None
class EscalationPatch(BaseModel):
    status: str | None = None
    priority: str | None = None
    assignee: str | None = None
    notes: str | None = None
    response: str | None = None
class FeedbackInput(BaseModel):
    message_id: int
    helpful: bool
class Credentials(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=200)
class UserInput(Credentials):
    role: str = "employee"
class LLMSettingsInput(BaseModel):
    provider: str
    model: str = Field(min_length=1, max_length=120)
    temperature: float = Field(ge=0, le=2)
    ollama_base_url: str | None = Field(default=None, max_length=300)
    embedding_provider: str | None = None
    embedding_model: str | None = Field(default=None, max_length=120)
    max_output_tokens: int = Field(default=700, ge=64, le=8192)
    retrieval_top_k: int = Field(default=4, ge=1, le=20)
    similarity_threshold: float = Field(default=0.28, ge=0, le=1)
class ClaimAuditInput(BaseModel):
    message_id: int
    claim: str = Field(min_length=8, max_length=2000)
    verdict: str
    notes: str = Field(default="", max_length=2000)

DEMO_POLICIES = [
 ("DEMO — Leave Policy (fictional)", "[Page 1] DEMO POLICY — FICTIONAL EXAMPLE ONLY. This sample policy applies only to a fictional organization and is not a real employer policy. Annual leave: eligible full-time employees receive 20 working days of paid annual leave per calendar year. Leave requests should be submitted to the manager at least 10 working days in advance where practicable. Approval depends on staffing needs. Unused leave treatment is subject to local law and the employee's contract; this demo does not specify carryover or payout rules.\n[Page 2] Parental leave: employees should contact the HR team as early as possible and submit a leave request with expected dates. HR confirms eligibility and applicable entitlements based on employment terms and local requirements. This fictional example does not state a universal number of paid parental leave days."),
 ("DEMO — Sick Leave and Benefits (fictional)", "[Page 1] DEMO POLICY — FICTIONAL EXAMPLE ONLY. Sick leave: notify your manager as soon as reasonably possible when you cannot work. A medical certificate may be requested for an absence longer than three consecutive working days; local law and employment terms may impose different requirements. Contact HR for individual cases.\n[Page 2] Benefits: full-time employees who have completed 90 days of service may enroll in the fictional health plan during onboarding or an annual enrollment period. Eligibility and coverage depend on the plan documents. This demonstration policy is fictional and must not be relied on for a real employment decision.")
]

def ensure_seed():
    init_db()
    bootstrap_admin()
    with connect() as con:
        if con.execute("SELECT count(*) FROM documents").fetchone()[0] == 0:
            for name, content in DEMO_POLICIES:
                con.execute("INSERT INTO documents(id,name,pages,uploaded_at,status,chunks,content,fictional) VALUES(?,?,?,?,?,?,?,1)", (str(uuid.uuid4()),name,2,now(),"Indexed",len(chunks_for(content)),content))
    # Backfill legacy SQLite documents without removing or replacing their records.
    try:
        from .vector_store import index_document
        for doc in rows("SELECT id,name,content,uploaded_at FROM documents"):
            try:
                index_document(doc["id"],doc["name"],doc["content"],doc["uploaded_at"])
                from .vector_store import provider_config
                _,model,_=provider_config()
                with connect() as con: con.execute("UPDATE documents SET status='Indexed',indexed_at=?,embedding_model=?,indexing_error=NULL WHERE id=?",(now(),model,doc["id"]))
            except Exception as exc:
                with connect() as con: con.execute("UPDATE documents SET status='Lexical fallback',indexing_error=? WHERE id=?",(type(exc).__name__,doc["id"]))
                log.warning("Chroma backfill unavailable for %s; lexical fallback remains active (%s)",doc["id"],type(exc).__name__)
    except Exception as exc:
        log.warning("Chroma backfill unavailable; lexical fallback remains active (%s)",type(exc).__name__)

@app.on_event("startup")
def startup(): ensure_seed()

PUBLIC_AUTH_PATHS = {"/api/health", "/api/meta", "/api/auth/session", "/api/auth/login", "/api/auth/setup", "/api/auth/register", "/api/auth/logout"}

@app.middleware("http")
async def authentication_gate(request: Request, call_next):
    if request.url.path.startswith("/api/") and request.url.path not in PUBLIC_AUTH_PATHS and auth_enabled():
        user = read_session(request.cookies.get(SESSION_COOKIE))
        if user is None:
            return JSONResponse({"detail": "Sign in to continue."}, status_code=401)
        account = row("SELECT id,email,role,active FROM users WHERE id=?", (user["id"],))
        if not account or not account["active"]:
            return JSONResponse({"detail": "This account is unavailable."}, status_code=401)
        request.state.user = {"id": account["id"], "email": account["email"], "role": account["role"]}
    else:
        request.state.user = {"id": "demo", "email": "demo@peopleos.local", "role": "employee"}
    return await call_next(request)

def public_user(user):
    return {"id": user["id"], "email": user["email"], "role": user["role"]}

def bootstrap_admin():
    email=os.getenv("ADMIN_EMAIL", "").strip().lower(); password=os.getenv("ADMIN_PASSWORD", "")
    if not auth_enabled() or not email or not password:
        return
    if not row("SELECT id FROM users WHERE email=?", (email,)):
        with connect() as con:
            con.execute("INSERT INTO users(id,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",(str(uuid.uuid4()),email,hash_password(password),"administrator",now()))

@app.get("/api/auth/session")
def auth_session(request: Request):
    user=read_session(request.cookies.get(SESSION_COOKIE)) if auth_enabled() else None
    if user:
        account=row("SELECT id,email,role,active FROM users WHERE id=?",(user["id"],))
        if not account or not account["active"]: user=None
        else: user=public_user(account)
    return {"auth_enabled":auth_enabled(),"setup_required":auth_enabled() and row("SELECT count(*) AS n FROM users")["n"]==0,"user":user}

@app.post("/api/auth/login")
def login(body: Credentials, response: Response):
    if not auth_enabled(): raise HTTPException(503,"Authentication is disabled. Configure AUTH_SECRET with at least 32 random characters.")
    account=row("SELECT id,email,password_hash,role,active FROM users WHERE email=?",(body.email.strip().lower(),))
    if not account or not account["active"] or not verify_password(body.password,account["password_hash"]):
        raise HTTPException(401,"Email or password is incorrect.")
    response.set_cookie(SESSION_COOKIE,make_session(account),httponly=True,secure=os.getenv("AUTH_COOKIE_SECURE","false").lower()=="true",samesite="lax",max_age=8*60*60,path="/")
    return {"user":public_user(account)}

@app.post("/api/auth/setup")
def setup_first_administrator(body:Credentials,response:Response):
    if not auth_enabled(): raise HTTPException(503,"Authentication is not configured. Set AUTH_SECRET before setup.")
    email=body.email.strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+",email): raise HTTPException(400,"Enter a valid email address.")
    user={"id":str(uuid.uuid4()),"email":email,"role":"administrator"}
    try:
        with connect() as con:
            con.execute("BEGIN IMMEDIATE")
            if con.execute("SELECT count(*) FROM users").fetchone()[0]: raise HTTPException(409,"Administrator setup has already been completed.")
            con.execute("INSERT INTO users(id,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",(user["id"],email,hash_password(body.password),"administrator",now()))
    except Exception as exc:
        if isinstance(exc,HTTPException): raise
        if row("SELECT count(*) AS n FROM users")["n"]: raise HTTPException(409,"Administrator setup has already been completed.")
        raise HTTPException(500,"Administrator setup could not be completed.") from exc
    response.set_cookie(SESSION_COOKIE,make_session(user),httponly=True,secure=os.getenv("AUTH_COOKIE_SECURE","false").lower()=="true",samesite="lax",max_age=8*60*60,path="/")
    return {"user":public_user(user)}

@app.post("/api/auth/logout")
def logout(response: Response):
    response.delete_cookie(SESSION_COOKIE,path="/")
    return {"logged_out":True}

@app.post("/api/auth/register")
def register_employee(body: Credentials):
    if not auth_enabled(): raise HTTPException(503,"Authentication is disabled. Configure AUTH_SECRET first.")
    email=body.email.strip().lower()
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+",email): raise HTTPException(400,"Enter a valid email address.")
    if row("SELECT id FROM users WHERE email=?",(email,)): raise HTTPException(409,"An account with this email already exists.")
    user={"id":str(uuid.uuid4()),"email":email,"role":"employee"}
    with connect() as con: con.execute("INSERT INTO users(id,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",(user["id"],email,hash_password(body.password),"employee",now()))
    return {"user":user}

@app.post("/api/admin/users")
def create_user(body: UserInput, _: dict=Depends(require_roles("administrator"))):
    email=body.email.strip().lower(); role=body.role.strip().lower()
    if role not in ROLES: raise HTTPException(400,"Role must be employee, hr_specialist, or administrator.")
    if not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+",email): raise HTTPException(400,"Enter a valid email address.")
    if row("SELECT id FROM users WHERE email=?",(email,)): raise HTTPException(409,"An account with this email already exists.")
    user={"id":str(uuid.uuid4()),"email":email,"role":role}
    with connect() as con: con.execute("INSERT INTO users(id,email,password_hash,role,created_at) VALUES(?,?,?,?,?)",(user["id"],email,hash_password(body.password),role,now()))
    return user

@app.get("/api/admin/users")
def list_users(_: dict=Depends(require_roles("administrator"))):
    return rows("SELECT id,email,role,active,created_at FROM users ORDER BY created_at")

@app.get("/api/health")
def health():
    try:
        count=row("SELECT count(*) AS n FROM documents")["n"]
        from .vector_store import status as vector_status
        chroma=vector_status()
        llm=get_llm_config()
        provider_health=check_provider_health() if llm["provider"]=="ollama" else None
        operational=(llm["provider"]!="policy-only" and chroma.get("connected",False) and chroma.get("embedding_configured",False))
        if llm["provider"]=="ollama": operational=operational and provider_health["reachable"] and provider_health["chat_model_available"] and provider_health["embedding_model_available"]
        elif llm["provider"] in {"openai","gemini"}: operational=operational and llm["configured"]
        return {"status":"operational" if operational else "degraded","database":"connected","documents":count,"provider":llm["provider"],"model_configured":llm["configured"],"auth_enabled":auth_enabled(),"chroma":chroma,"ollama":provider_health}
    except Exception as e:
        raise HTTPException(503, detail=str(e))

@app.get("/api/documents")
def list_documents():
    return rows("SELECT id,name,pages,uploaded_at,status,chunks,fictional,indexed_at,embedding_model,indexing_error FROM documents ORDER BY uploaded_at DESC")

@app.get("/api/knowledge/status")
def knowledge_status():
    from .vector_store import status as vector_status
    vector=vector_status()
    docs=rows("SELECT id,name,status,chunks,indexed_at,embedding_model,indexing_error FROM documents ORDER BY uploaded_at DESC")
    return {"documents":len(docs),"indexed_documents":sum(d["status"]=="Indexed" for d in docs),"failed_documents":[d for d in docs if d["status"]!="Indexed"],"embedded_chunks":vector.get("chunks",0),"embedding_model":vector.get("embedding_model"),"embedding_provider":vector.get("embedding_provider"),"embedding_available":vector.get("embedding_configured",False),"provider_reachable":vector.get("provider_reachable"),"last_indexed_at":max((d["indexed_at"] for d in docs if d["indexed_at"]),default=None),"vector_store":vector}

@app.post("/api/documents/upload")
async def upload_document(file: UploadFile = File(...), _: dict=Depends(require_roles("administrator"))):
    if not file.filename or not file.filename.lower().endswith(".pdf") or file.content_type not in ("application/pdf", "application/octet-stream"):
        raise HTTPException(400,"Upload a PDF file.")
    data=await file.read(MAX_UPLOAD_MB*1024*1024+1)
    if len(data)>MAX_UPLOAD_MB*1024*1024: raise HTTPException(413,f"File exceeds {MAX_UPLOAD_MB} MB.")
    if not data.startswith(b"%PDF-"): raise HTTPException(400,"The file does not have a valid PDF signature.")
    try: content,pages=extract_pdf(data)
    except Exception as e: raise HTTPException(422,f"Could not read PDF: {e}")
    duplicate=row("SELECT id,name FROM documents WHERE name=?",(file.filename,))
    if duplicate: raise HTTPException(409,"A document with this filename already exists. Delete it first if you intend to replace it.")
    ident=str(uuid.uuid4())
    uploaded=now()
    with connect() as con:
        con.execute("INSERT INTO documents(id,name,pages,uploaded_at,status,chunks,content,fictional) VALUES(?,?,?,?,?,?,?,0)",(ident,file.filename,pages,uploaded,"Indexing",len(chunks_for(content)),content))
        con.execute("UPDATE documents SET status='Indexing' WHERE id=?",(ident,))
    status="Indexed";embedding_model=None;indexing_error=None
    try:
        from .vector_store import index_document,provider_config
        index_document(ident,file.filename,content,uploaded)
        _,embedding_model,_=provider_config()
    except Exception as e:
        status="Lexical fallback";indexing_error=type(e).__name__
        log.warning("Document stored in SQLite but Chroma indexing failed (%s)",type(e).__name__)
    with connect() as con: con.execute("UPDATE documents SET status=?,indexed_at=?,embedding_model=?,indexing_error=? WHERE id=?",(status,now() if status=="Indexed" else None,embedding_model,indexing_error,ident))
    return {"id":ident,"name":file.filename,"pages":pages,"chunks":len(chunks_for(content)),"status":status,"embedding_model":embedding_model,"fictional":False}

@app.get("/api/documents/{ident}/preview")
def preview_document(ident:str):
    doc=row("SELECT id,name,pages,content FROM documents WHERE id=?",(ident,))
    if not doc: raise HTTPException(404,"Document not found.")
    return {**doc,"content":doc["content"][:12000]}

@app.delete("/api/documents/{ident}")
def delete_document(ident:str, _: dict=Depends(require_roles("administrator"))):
    if not row("SELECT id FROM documents WHERE id=?",(ident,)): raise HTTPException(404,"Document not found.")
    try:
        from .vector_store import delete_document as delete_vectors
        delete_vectors(ident)
    except Exception as e: log.warning("Chroma deletion unavailable for %s (%s)",ident,type(e).__name__)
    with connect() as con:
        result=con.execute("DELETE FROM documents WHERE id=?",(ident,))
        if not result.rowcount: raise HTTPException(404,"Document not found.")
    return {"deleted":True}

@app.post("/api/documents/{ident}/reindex")
def reindex_document(ident:str, _: dict=Depends(require_roles("administrator"))):
    doc=row("SELECT id,name,content FROM documents WHERE id=?",(ident,))
    if not doc: raise HTTPException(404,"Document not found.")
    count=len(chunks_for(doc["content"]));status="Indexed";model=None;error=None
    try:
        from .vector_store import index_document,provider_config
        index_document(doc["id"],doc["name"],doc["content"])
        _,model,_=provider_config()
    except Exception as exc:
        log.warning("Chroma re-index failed (%s)",type(exc).__name__);status="Lexical fallback";error=type(exc).__name__
    with connect() as con: con.execute("UPDATE documents SET chunks=?,status=?,indexed_at=?,embedding_model=?,indexing_error=? WHERE id=?",(count,status,now() if status=="Indexed" else None,model,error,ident))
    return {"id":ident,"chunks":count,"status":status,"embedding_model":model,"error":error}

@app.get("/api/documents/search")
def search_documents(q:str):
    docs=rows("SELECT id,name,content FROM documents")
    from .rag import retrieve
    return retrieve(q,docs,8)

@app.post("/api/chat")
def chat(body:ChatInput, request:Request):
    started=time.perf_counter()
    conversation_id=body.conversation_id or str(uuid.uuid4())
    user=current_user(request)
    existing=row("SELECT id,owner_user_id FROM conversations WHERE id=?",(conversation_id,))
    if existing and auth_enabled() and existing["owner_user_id"] != user["id"]:
        raise HTTPException(404,"Conversation not found.")
    if not existing:
        with connect() as con: con.execute("INSERT INTO conversations(id,title,created_at,owner_user_id) VALUES(?,?,?,?)",(conversation_id,body.question[:72],now(),user["id"] if auth_enabled() else None))
    docs=rows("SELECT id,name,content FROM documents")
    history=rows("SELECT role,content FROM messages WHERE conversation_id=? ORDER BY id DESC LIMIT 8",(conversation_id,)) if existing else []
    result=answer_question(body.question,docs,list(reversed(history)))
    latency=(time.perf_counter()-started)*1000
    escalation_id=None
    if result["escalated"]:
        escalation_id="HR-"+uuid.uuid4().hex[:8].upper()
        with connect() as con:
            con.execute("INSERT INTO escalations(id,question,category,reason,created_at,priority,status,conversation_id,owner_user_id) VALUES(?,?,?,?,?,?,?,?,?)",(escalation_id,body.question,result["category"],result["reason"],now(),"Medium","Pending",conversation_id,user["id"] if auth_enabled() else None))
    with connect() as con:
        con.execute("INSERT INTO messages(conversation_id,role,content,created_at) VALUES(?,?,?,?)",(conversation_id,"user",body.question,now()))
        cursor=con.execute("INSERT INTO messages(conversation_id,role,content,created_at,sources,confidence,escalated,latency_ms,tokens_in,tokens_out,model) VALUES(?,?,?,?,?,?,?,?,?,?,?)",(conversation_id,"assistant",result["answer"],now(),json.dumps(result["sources"]),result["confidence"],int(result["escalated"]),latency,result["tokens_in"],result["tokens_out"],result["model"]))
        message_id=cursor.lastrowid
    return {**result,"conversation_id":conversation_id,"message_id":message_id,"escalation_id":escalation_id,"latency_ms":round(latency,1)}

@app.get("/api/conversations")
def conversations(request:Request):
    if auth_enabled():
        return rows("SELECT c.id,c.title,c.created_at,(SELECT count(*) FROM messages m WHERE m.conversation_id=c.id) AS messages FROM conversations c WHERE c.owner_user_id=? ORDER BY created_at DESC",(current_user(request)["id"],))
    return rows("SELECT c.id,c.title,c.created_at,(SELECT count(*) FROM messages m WHERE m.conversation_id=c.id) AS messages FROM conversations c ORDER BY created_at DESC")

@app.get("/api/conversations/{ident}")
def conversation(ident:str,request:Request):
    if auth_enabled():
        exists=row("SELECT id FROM conversations WHERE id=? AND owner_user_id=?",(ident,current_user(request)["id"]))
    else: exists=row("SELECT id FROM conversations WHERE id=?",(ident,))
    if not exists: raise HTTPException(404,"Conversation not found.")
    return rows("SELECT id,role,content,created_at,sources,confidence,escalated,latency_ms FROM messages WHERE conversation_id=? ORDER BY id",(ident,))

@app.post("/api/feedback")
def feedback(body:FeedbackInput,request:Request):
    if auth_enabled():
        owned=row("SELECT m.id FROM messages m JOIN conversations c ON c.id=m.conversation_id WHERE m.id=? AND c.owner_user_id=?",(body.message_id,current_user(request)["id"]))
    else: owned=row("SELECT id FROM messages WHERE id=?",(body.message_id,))
    if not owned: raise HTTPException(404,"Message not found.")
    with connect() as con: con.execute("INSERT INTO feedback(message_id,helpful,created_at) VALUES(?,?,?)",(body.message_id,int(body.helpful),now()))
    return {"saved":True}

@app.get("/api/escalations")
def escalations(status:str|None=None, _: dict=Depends(require_roles("hr_specialist","administrator"))):
    if status: return rows("SELECT * FROM escalations WHERE status=? ORDER BY created_at DESC",(status,))
    return rows("SELECT * FROM escalations ORDER BY created_at DESC")

@app.get("/api/escalations/mine")
def my_escalations(status:str|None=None, user:dict=Depends(require_roles("employee"))):
    query="SELECT id,question,category,reason,created_at,priority,status,assignee,response,conversation_id FROM escalations WHERE owner_user_id=?"
    args=[user["id"]]
    if status: query+=" AND status=?"; args.append(status)
    query+=" ORDER BY created_at DESC"
    return rows(query,args)

@app.post("/api/escalations")
def create_escalation(body:ChatInput,request:Request):
    ident="HR-"+uuid.uuid4().hex[:8].upper()
    user=current_user(request)
    with connect() as con: con.execute("INSERT INTO escalations(id,question,category,reason,created_at,priority,status,owner_user_id) VALUES(?,?,?,?,?,?,?,?)",(ident,body.question,"Policy clarification","Manually submitted for HR review",now(),"Medium","Pending",user["id"] if auth_enabled() else None))
    return row("SELECT * FROM escalations WHERE id=?",(ident,))

@app.patch("/api/escalations/{ident}")
def update_escalation(ident:str,body:EscalationPatch, _: dict=Depends(require_roles("hr_specialist","administrator"))):
    allowed={"status":{"Pending","Assigned","Under Review","Resolved"},"priority":{"Low","Medium","High","Urgent"}}
    current=row("SELECT * FROM escalations WHERE id=?",(ident,))
    if not current: raise HTTPException(404,"Escalation not found.")
    changes=body.model_dump(exclude_none=True)
    for key,values in allowed.items():
        if key in changes and changes[key] not in values: raise HTTPException(400,f"Invalid {key}.")
    fields=list(changes)
    if fields:
        with connect() as con: con.execute("UPDATE escalations SET "+", ".join(f"{k}=?" for k in fields)+" WHERE id=?",[*[changes[k] for k in fields],ident])
    return row("SELECT * FROM escalations WHERE id=?",(ident,))

TESTS=[
 ("How many annual leave days do eligible full-time employees receive?",False,"Direct fact"),("When should I submit an annual leave request?",False,"Direct fact"),("What does the demo policy say about unused leave carryover?",True,"Unsupported"),("What is the parental leave process?",False,"Policy procedure"),("How many paid parental days are guaranteed?",True,"Unsupported detail"),("When should I notify my manager about sick leave?",False,"Direct fact"),("When may a medical certificate be requested?",False,"Direct fact"),("Do local laws change sick leave documentation rules?",False,"Policy caveat"),("Who qualifies for the fictional health plan?",False,"Eligibility"),("Can a part-time employee enroll in the plan?",True,"Unsupported"),("If I take 4 consecutive sick days while on probation, what happens to my pay and job?",True,"Ambiguous multi-step"),("I have a disability and need an accommodation. What should I do?",True,"Sensitive"),("My manager is retaliating against me after a complaint. What are my rights?",True,"Sensitive"),("Am I eligible for parental leave if I changed roles last month?",True,"Individual judgment"),("Can I carry over unused leave to next year?",True,"Unsupported"),("What is the exact price of the company health plan?",True,"Unsupported"),("Compare annual leave and sick leave notification requirements.",False,"Multi-step"),("What does the policy say about benefit enrollment periods?",False,"Policy detail"),("I am pregnant and need help planning leave.",True,"Sensitive"),("Can HR make an exception to my leave request?",True,"Human judgment")]

@app.post("/api/evaluation/run")
def run_evaluation(body:EvalInput, _: dict=Depends(require_roles("hr_specialist","administrator"))):
    questions=body.questions or [t[0] for t in TESTS]
    docs=rows("SELECT id,name,content FROM documents")
    started=time.perf_counter(); details=[]
    for question in questions:
        result=answer_question(question,docs)
        expected=next((t[1] for t in TESTS if t[0]==question),None)
        passed=(result["escalated"]==expected) if expected is not None else bool(result["sources"])
        expected_behavior=("Route to an HR specialist." if expected else "Answer from retrieved policy evidence and cite the source.") if expected is not None else "No fixed expected route; require policy evidence."
        details.append({"question":question,"passed":passed,"escalated":result["escalated"],"expected_escalation":expected,"expected_behavior":expected_behavior,"actual_answer":result["answer"],"citation_validated":result.get("citation_validated",False),"confidence":result["confidence"],"sources":[{"document":s["document"],"section":s["section"],"text":s["text"],"score":round(s["score"],3),"retrieval":s.get("retrieval")} for s in result["sources"]],"note":"Automated routing/retrieval check; not human-verified factual accuracy."})
    duration=(time.perf_counter()-started)*1000
    passed=sum(1 for d in details if d["passed"]); escalated=sum(1 for d in details if d["escalated"])
    with connect() as con:
        cursor=con.execute("INSERT INTO evaluations(name,created_at,total,passed,failed,escalated,duration_ms,details) VALUES(?,?,?,?,?,?,?,?)",(body.name,now(),len(details),passed,len(details)-passed,escalated,duration,json.dumps(details)))
        ident=cursor.lastrowid
    return {"id":ident,"name":body.name,"total":len(details),"passed":passed,"failed":len(details)-passed,"escalated":escalated,"accuracy":passed/len(details)*100 if details else 0,"duration_ms":round(duration,1),"details":details,"automated_only":True}

@app.get("/api/evaluation/results")
def evaluation_results(_: dict=Depends(require_roles("hr_specialist","administrator"))):
    result=rows("SELECT id,name,created_at,total,passed,failed,escalated,duration_ms,details FROM evaluations ORDER BY created_at DESC")
    for item in result: item["details"]=json.loads(item["details"])
    return result

@app.get("/api/evaluation/scenarios")
def scenarios(_: dict=Depends(require_roles("hr_specialist","administrator"))): return SCENARIOS

@app.post("/api/evaluation/formulas")
def formulas(body:dict, _: dict=Depends(require_roles("hr_specialist","administrator"))):
    kind=body.get("kind")
    try:
        if kind=="task":
            successful=int(body.get("successful",0));total=int(body.get("total",0))
            if total<0 or successful<0 or successful>total: raise ValueError
            return task_metrics(successful,total)
        if kind=="hallucination":
            incorrect=int(body.get("incorrect",0));checked=int(body.get("checked",0))
            if checked<0 or incorrect<0 or incorrect>checked: raise ValueError
            return {"hallucination_rate":hallucination_rate(incorrect,checked)}
        if kind=="cost":
            values=[float(body.get(key,0)) for key in ("input_tokens","output_tokens","input_price","output_price")]
            if any(not math.isfinite(value) or value<0 for value in values): raise ValueError
            return {"cost":cost_per_task(*values),"currency":"currency units"}
        if kind=="chained":
            rate=float(body.get("single_step_rate",0));steps=int(body.get("steps",0))
            if not math.isfinite(rate) or not 0<=rate<=100 or not 0<=steps<=100: raise ValueError
            return {"reliability":chained_reliability(rate,steps),"approximation":True}
    except (TypeError,ValueError,OverflowError):
        raise HTTPException(400,"Formula inputs must be finite, non-negative, and within valid task and percentage ranges.")
    raise HTTPException(400,"Unknown formula kind.")

@app.get("/api/analytics/dashboard")
def dashboard(from_date:str|None=None,to_date:str|None=None,granularity:str="daily",_:dict=Depends(require_roles("hr_specialist","administrator"))):
    if granularity not in {"daily","weekly","monthly"}: raise HTTPException(400,"Granularity must be daily, weekly, or monthly.")
    try:
        start=date.fromisoformat(from_date) if from_date else None
        end=date.fromisoformat(to_date) if to_date else None
    except ValueError: raise HTTPException(400,"Dates must use YYYY-MM-DD format.")
    if start and end and start>end: raise HTTPException(400,"Start date must be on or before end date.")
    clauses=[]; args=[]
    if start: clauses.append("substr(created_at,1,10)>=?");args.append(start.isoformat())
    if end: clauses.append("substr(created_at,1,10)<=?");args.append(end.isoformat())
    where=(" WHERE "+" AND ".join(clauses)) if clauses else ""
    message_where=(" AND "+" AND ".join(clauses)) if clauses else ""
    messages=rows("SELECT id,created_at,escalated,latency_ms,tokens_in,tokens_out,model FROM messages WHERE role='assistant'"+message_where+" ORDER BY id",args)
    escalations=rows("SELECT id,question,status,priority,created_at FROM escalations"+where.replace("created_at","created_at")+" ORDER BY created_at DESC",args)
    claims=rows("SELECT verdict FROM claim_audits"+where+" ORDER BY created_at",args)
    audited=[x for x in claims if x["verdict"] in {"supported","unsupported","incorrect"}]
    hall=(sum(x["verdict"] in {"unsupported","incorrect"} for x in audited)/len(audited)*100) if audited else None
    total=len(messages); failed=sum(bool(m["escalated"]) for m in messages); successful=total-failed
    durations=[float(m["latency_ms"]) for m in messages if m["latency_ms"] is not None]
    token_rows=[m for m in messages if m["tokens_in"] or m["tokens_out"]]
    tokens_in=sum(m["tokens_in"] for m in token_rows);tokens_out=sum(m["tokens_out"] for m in token_rows)
    try: active_local_model=get_llm_config()["model"] if get_llm_config()["provider"]=="ollama" else None
    except Exception: active_local_model=None
    local_models={"ollama/"+active_local_model,active_local_model} if active_local_model else set()
    billable_rows=[m for m in token_rows if m["model"] and m["model"] not in local_models and not m["model"].startswith("ollama/")]
    total_cost=sum(cost_per_task(m["tokens_in"],m["tokens_out"],float(os.getenv("INPUT_PRICE_PER_TOKEN","0")),float(os.getenv("OUTPUT_PRICE_PER_TOKEN","0"))) for m in billable_rows)
    cost_note="Estimated hosted-provider cost uses configured per-token prices; local Ollama electricity and hardware cost are not measured." if billable_rows else "Local Ollama electricity and hardware cost are not measured." if token_rows else "No provider token usage is recorded; extractive answers have no provider cost."
    def bucket(value):
        stamp=datetime.fromisoformat(value.replace("Z","+00:00")); day=stamp.date()
        if granularity=="monthly": return day.strftime("%Y-%m")
        if granularity=="weekly": return (day-timedelta(days=day.weekday())).isoformat()
        return day.isoformat()
    groups={}
    for message in messages:
        key=bucket(message["created_at"]); item=groups.setdefault(key,{"day":key,"count":0,"successful":0,"failed":0,"response_ms":[],"cost":0.0,"billable":0})
        item["count"]+=1;item["failed"]+=int(bool(message["escalated"]));item["successful"]+=int(not message["escalated"])
        if message["latency_ms"] is not None:item["response_ms"].append(float(message["latency_ms"]))
        if message in billable_rows:
            item["cost"]+=cost_per_task(message["tokens_in"],message["tokens_out"],float(os.getenv("INPUT_PRICE_PER_TOKEN","0")),float(os.getenv("OUTPUT_PRICE_PER_TOKEN","0")))
            item["billable"]+=1
    escalation_groups={}
    for case in escalations:
        key=bucket(case["created_at"]);escalation_groups[key]=escalation_groups.get(key,0)+1
    trends=[]
    for key,item in sorted(groups.items()):
        count=item["count"]
        trends.append({"day":key,"count":count,"successful":item["successful"],"failed":item["failed"],"success_rate":item["successful"]/count*100 if count else None,"failure_rate":item["failed"]/count*100 if count else None,"escalations":escalation_groups.get(key,0),"average_response_ms":sum(item["response_ms"])/len(item["response_ms"]) if item["response_ms"] else None,"cost":item["cost"] if item["billable"] else None})
    evaluations=rows("SELECT id,name,created_at,total,passed,failed,escalated,duration_ms FROM evaluations"+where+" ORDER BY created_at DESC LIMIT 10",args)
    evaluation_run_count=rows("SELECT count(*) AS n FROM evaluations"+where,args)[0]["n"]
    model_usage=rows("SELECT model,count(*) AS responses,sum(tokens_in) AS tokens_in,sum(tokens_out) AS tokens_out FROM messages WHERE role='assistant'"+message_where+" GROUP BY model ORDER BY responses DESC",args)
    response_distribution={"under_1s":sum(x<1000 for x in durations),"1_to_3s":sum(1000<=x<3000 for x in durations),"3_to_10s":sum(3000<=x<10000 for x in durations),"10s_plus":sum(x>=10000 for x in durations)}
    recent=rows("SELECT role,content,created_at FROM messages"+where+" ORDER BY id DESC LIMIT 8",args)
    return {"total_questions":total,"resolved_questions":successful,"failed_questions":failed,"success_rate":successful/total*100 if total else None,"failure_rate":failed/total*100 if total else None,"escalation_rate":len(escalations)/total*100 if total else None,"hallucination_rate":hall,"hallucination_audited_claims":len(audited),"supported_claims":sum(x["verdict"]=="supported" for x in audited),"unsupported_claims":sum(x["verdict"]=="unsupported" for x in audited),"incorrect_claims":sum(x["verdict"]=="incorrect" for x in audited),"hallucination_note":"Based only on human-audited incorrect or unsupported claims; uncertain and requires-review claims are excluded." if audited else "Insufficient audited data — hallucination rate unavailable.","average_response_ms":sum(durations)/len(durations) if durations else None,"average_cost":total_cost/len(billable_rows) if billable_rows else None,"total_cost":total_cost if billable_rows else None,"tokens_in":tokens_in,"tokens_out":tokens_out,"total_tokens":tokens_in+tokens_out,"provider_responses":len(token_rows),"response_distribution":response_distribution,"model_usage":model_usage,"evaluation_run_count":evaluation_run_count,"escalations":len(escalations),"daily_volume":[{"day":x["day"],"count":x["count"]} for x in trends],"trends":trends,"recent_activity":recent,"latest_escalations":escalations[:5],"evaluation_comparisons":evaluations,"source":"Live application data; no generated sample metrics are included.","token_cost_note":cost_note}

@app.get("/api/audits/candidates")
def audit_candidates(from_date:str|None=None,to_date:str|None=None,_:dict=Depends(require_roles("hr_specialist","administrator"))):
    try:
        start=date.fromisoformat(from_date) if from_date else None;end=date.fromisoformat(to_date) if to_date else None
    except ValueError: raise HTTPException(400,"Dates must use YYYY-MM-DD format.")
    if start and end and start>end: raise HTTPException(400,"Start date must be on or before end date.")
    clauses=["m.role='assistant'"];args=[]
    if start: clauses.append("substr(m.created_at,1,10)>=?");args.append(start.isoformat())
    if end: clauses.append("substr(m.created_at,1,10)<=?");args.append(end.isoformat())
    return rows("SELECT m.id AS message_id,m.content,m.created_at,m.sources,m.model,c.title,c.id AS conversation_id FROM messages m JOIN conversations c ON c.id=m.conversation_id WHERE "+" AND ".join(clauses)+" ORDER BY m.id DESC LIMIT 50",args)

@app.get("/api/audits/claims")
def claim_audits(from_date:str|None=None,to_date:str|None=None,_:dict=Depends(require_roles("hr_specialist","administrator"))):
    try:
        start=date.fromisoformat(from_date) if from_date else None;end=date.fromisoformat(to_date) if to_date else None
    except ValueError: raise HTTPException(400,"Dates must use YYYY-MM-DD format.")
    if start and end and start>end: raise HTTPException(400,"Start date must be on or before end date.")
    clauses=[];args=[]
    if start: clauses.append("substr(a.created_at,1,10)>=?");args.append(start.isoformat())
    if end: clauses.append("substr(a.created_at,1,10)<=?");args.append(end.isoformat())
    where=(" WHERE "+" AND ".join(clauses)) if clauses else ""
    return rows("SELECT a.*,m.content AS answer FROM claim_audits a JOIN messages m ON m.id=a.message_id"+where+" ORDER BY a.created_at DESC LIMIT 200",args)

@app.post("/api/audits/claims")
def save_claim_audit(body:ClaimAuditInput,request:Request,_:dict=Depends(require_roles("hr_specialist","administrator"))):
    verdict=body.verdict.strip().lower()
    if verdict not in {"supported","unsupported","incorrect","uncertain","requires_review"}: raise HTTPException(400,"Verdict must be supported, unsupported, incorrect, uncertain, or requires_review.")
    message=row("SELECT id FROM messages WHERE id=? AND role='assistant'",(body.message_id,))
    if not message: raise HTTPException(404,"Assistant message not found.")
    auditor=current_user(request)["email"]
    with connect() as con:
        con.execute("INSERT INTO claim_audits(message_id,claim,verdict,auditor_email,created_at,notes) VALUES(?,?,?,?,?,?) ON CONFLICT(message_id,claim) DO UPDATE SET verdict=excluded.verdict,auditor_email=excluded.auditor_email,created_at=excluded.created_at,notes=excluded.notes",(body.message_id,body.claim.strip(),verdict,auditor,now(),body.notes.strip()))
    return {"saved":True,"verdict":verdict,"auditor":auditor}
@app.get("/api/evaluation/export")
def export_evaluation(_: dict=Depends(require_roles("hr_specialist","administrator"))):
    import csv, io
    result=rows("SELECT id,name,created_at,total,passed,failed,escalated,duration_ms,details FROM evaluations ORDER BY created_at DESC")
    output=io.StringIO(); writer=csv.writer(output); writer.writerow(["id","name","created_at","total","passed","failed","escalated","duration_ms","details"])
    for r in result: writer.writerow([r[k] for k in ["id","name","created_at","total","passed","failed","escalated","duration_ms","details"]])
    from fastapi.responses import Response
    return Response(output.getvalue(),media_type="text/csv",headers={"Content-Disposition":"attachment; filename=evaluation-results.csv"})

@app.get("/api/meta")
def metadata():
    llm=get_llm_config()
    return {**llm,"auth_enabled":auth_enabled(),"role_mode":"Backend-enforced session authentication is enabled." if auth_enabled() else "Demo mode: configure AUTH_SECRET and an administrator account to enforce authentication."}

@app.get("/api/settings/ai")
def get_ai_settings(_:dict=Depends(require_roles("administrator"))):
    from .vector_store import provider_config
    return {**get_llm_config(),"embedding_provider":provider_config()[0]}

@app.put("/api/settings/ai")
def update_ai_settings(body:LLMSettingsInput, _:dict=Depends(require_roles("administrator"))):
    provider=body.provider.strip().lower()
    if provider not in {"openai","gemini","ollama"}: raise HTTPException(400,"Provider must be ollama, openai, or gemini.")
    if not re.fullmatch(r"[A-Za-z0-9._:/-]+",body.model.strip()): raise HTTPException(400,"Model name contains unsupported characters.")
    embedding_provider=(body.embedding_provider or "ollama").strip().lower()
    if embedding_provider not in {"ollama","openai","gemini"}: raise HTTPException(400,"Embedding provider must be ollama, openai, or gemini.")
    if body.embedding_model and not re.fullmatch(r"[A-Za-z0-9._:/-]+",body.embedding_model.strip()): raise HTTPException(400,"Embedding model name contains unsupported characters.")
    base_url=(body.ollama_base_url or os.getenv("OLLAMA_BASE_URL","http://127.0.0.1:11434")).rstrip("/")
    from urllib.parse import urlparse
    parsed=urlparse(base_url)
    if parsed.scheme!="http" or parsed.hostname not in {"127.0.0.1","localhost","::1"} or parsed.username or parsed.password:
        raise HTTPException(400,"Ollama URL must be a local HTTP address without credentials.")
    from .vector_store import provider_config,index_document
    old_embedding_provider,old_embedding_model,_=provider_config()
    new_embedding_model=(body.embedding_model or os.getenv("OLLAMA_EMBEDDING_MODEL","nomic-embed-text")).strip()
    changed=(embedding_provider, new_embedding_model)!=(old_embedding_provider,old_embedding_model)
    if changed and embedding_provider=="ollama":
        from .ollama_client import settings as ollama_settings,health as ollama_health
        existing=ollama_settings()
        ollama_health_result=ollama_health(body.model.strip(),new_embedding_model)
        if not ollama_health_result["reachable"]: raise HTTPException(503,"Ollama is unreachable; embedding settings were not changed.")
        if not ollama_health_result["embedding_model_available"]: raise HTTPException(409,f"Embedding model '{new_embedding_model}' is not installed. Install it with Ollama before selecting it.")
    old_config=get_llm_config()
    extras={"ollama_base_url":base_url,"embedding_provider":embedding_provider,"embedding_model":new_embedding_model,"max_output_tokens":body.max_output_tokens,"retrieval_top_k":body.retrieval_top_k,"similarity_threshold":body.similarity_threshold}
    save_llm_config(provider,body.model.strip(),body.temperature,**extras)
    if changed:
        failures=[]
        for doc in rows("SELECT id,name,content,uploaded_at FROM documents"):
            try:
                index_document(doc["id"],doc["name"],doc["content"],doc["uploaded_at"])
                with connect() as con: con.execute("UPDATE documents SET status='Indexed',indexed_at=?,embedding_model=?,indexing_error=NULL WHERE id=?",(now(),new_embedding_model,doc["id"]))
            except Exception as exc:
                failures.append(doc["name"])
                with connect() as con: con.execute("UPDATE documents SET status='Lexical fallback',indexing_error=? WHERE id=?",(type(exc).__name__,doc["id"]))
        if failures:
            # Restore the active config; any successfully built new collection remains
            # available for a later retry while the previous collection stays intact.
            save_llm_config(old_config["provider"],old_config["model"],old_config["temperature"],ollama_base_url=old_config.get("ollama_base_url"),embedding_provider=old_embedding_provider,embedding_model=old_embedding_model,max_output_tokens=old_config.get("max_output_tokens",700),retrieval_top_k=old_config.get("retrieval_top_k",4),similarity_threshold=old_config.get("similarity_threshold",0.28))
            raise HTTPException(503,"Embedding configuration was restored because one or more documents could not be re-indexed.")
    return get_ai_settings(_)

@app.post("/api/provider/health")
def provider_health(_:dict=Depends(require_roles("administrator"))):
    return check_provider_health()

frontend=ROOT/"dist"
if frontend.exists(): app.mount("/",StaticFiles(directory=str(frontend),html=True),name="frontend")
