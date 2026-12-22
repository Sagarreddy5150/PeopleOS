import os
import socket
import subprocess
import sys
import tempfile
import time
import http.cookiejar
import pytest
from contextlib import contextmanager
from io import BytesIO
from urllib.error import HTTPError
from urllib.request import Request, urlopen

_tmp = tempfile.TemporaryDirectory(prefix="hr-agent-tests-")
os.environ["DATABASE_PATH"] = os.path.join(_tmp.name, "test.sqlite3")
os.environ.pop("OPENAI_API_KEY", None)
os.environ.pop("GEMINI_API_KEY", None)

from reportlab.pdfgen import canvas
import json

from backend.evaluation import chained_reliability, cost_per_task, hallucination_rate, task_metrics
from backend.rag import extract_pdf, retrieve, SENSITIVE


def make_pdf(text):
    output = BytesIO()
    pdf = canvas.Canvas(output)
    pdf.drawString(72, 720, text)
    pdf.save()
    return output.getvalue()


@contextmanager
def api_server(auth=False,setup=False):
    temp = tempfile.TemporaryDirectory(prefix="hr-agent-api-")
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    env = os.environ.copy()
    env["DATABASE_PATH"] = os.path.join(temp.name, "test.sqlite3")
    env["CHROMA_PATH"] = os.path.join(temp.name, "chroma")
    env.pop("OPENAI_API_KEY", None)
    env.pop("GEMINI_API_KEY", None)
    env.pop("AUTH_SECRET", None)
    env.pop("ADMIN_EMAIL", None)
    env.pop("ADMIN_PASSWORD", None)
    # Keep request-level tests isolated from the developer's Ollama service and .env.
    env["AUTH_SECRET"]=""
    env["ADMIN_EMAIL"]=""
    env["ADMIN_PASSWORD"]=""
    env["LLM_PROVIDER"]="policy-only"
    env["EMBEDDING_PROVIDER"]="policy-only"
    if auth:
        env["AUTH_SECRET"]="test-auth-secret-that-is-at-least-32-bytes-long"
        if not setup:
            env["ADMIN_EMAIL"]="admin@example.test"
            env["ADMIN_PASSWORD"]="CorrectHorseBattery42!"
    process = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.main:app", "--host", "127.0.0.1", "--port", str(port)], env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    base = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            if process.poll() is not None:
                raise RuntimeError("API server exited during startup")
            try:
                with urlopen(base + "/api/health", timeout=1) as response:
                    if response.status == 200: break
            except Exception:
                time.sleep(.1)
        else:
            raise RuntimeError("API server did not become ready")
        yield base
    finally:
        process.terminate()
        try: process.wait(timeout=5)
        except subprocess.TimeoutExpired: process.kill()
        temp.cleanup()


def request(base, path, method="GET", payload=None, data=None, content_type="application/json"):
    body = json.dumps(payload).encode() if payload is not None else data
    req = Request(base + path, data=body, method=method, headers={"Content-Type":content_type} if body is not None else {})
    try:
        with urlopen(req, timeout=10) as response:
            content = response.read()
            return response.status, json.loads(content) if content and "json" in response.headers.get("Content-Type", "") else content
    except HTTPError as error:
        return error.code, error.read()


def cookie_request(opener, base, path, method="GET", payload=None):
    body=json.dumps(payload).encode() if payload is not None else None
    req=Request(base+path,data=body,method=method,headers={"Content-Type":"application/json"} if body is not None else {})
    try:
        with opener.open(req,timeout=10) as response:
            content=response.read()
            return response.status,json.loads(content) if content else None
    except HTTPError as error:
        content=error.read()
        try: content=json.loads(content)
        except Exception: pass
        return error.code,content


def test_case_study_formulas():
    assert task_metrics(184, 200) == {"success_rate": 92.0, "failure_rate": 8.0, "failed": 16}
    assert hallucination_rate(8, 250) == 3.2
    assert cost_per_task(2000, 500, .001, .002) == 3.0
    assert round(chained_reliability(92, 4), 4) == round(.92**4 * 100, 4)


def test_pdf_extraction_and_retrieval():
    text, pages = extract_pdf(make_pdf("Fictional policy: annual leave entitlement is 20 days."))
    assert pages == 1 and "20 days" in text
    matches = retrieve("annual leave entitlement", [{"name": "test.pdf", "content": text}])
    assert matches and matches[0]["document"] == "test.pdf"
    assert SENSITIVE.search("I am pregnant and need help planning leave.")
    assert SENSITIVE.search("My manager retaliated against me.")


def test_personalized_sensitive_questions_escalate(monkeypatch):
    from backend import assistant
    from backend.db import init_db
    init_db()
    evidence=[{"document":"demo.pdf","document_id":"demo","section":"Page 1","text":"Policy excerpt for testing.","score":0.9,"retrieval":"chroma_cosine"}]
    monkeypatch.setattr(assistant,"retrieve",lambda *args,**kwargs:evidence)
    pregnancy=assistant.answer("I am pregnant and need help planning leave.",[])
    eligibility=assistant.answer("Am I eligible for parental leave if I changed roles last month?",[])
    assert pregnancy["escalated"] and pregnancy["reason"]=="Sensitive or judgment-dependent employee matter"
    assert pregnancy["citation_validated"] is False
    assert eligibility["escalated"] and eligibility["reason"]=="Sensitive or judgment-dependent employee matter"


def test_requested_policy_details_are_not_inferred():
    from backend.assistant import _requested_detail_is_missing
    parental=[{"text":"This fictional example does not state a universal number of paid parental leave days."}]
    benefits=[{"text":"Full-time employees may enroll during onboarding or annual enrollment. Eligibility depends on plan documents."}]
    sick=[{"text":"Notify your manager when unable to work. A medical certificate may be requested after three consecutive working days."}]
    assert _requested_detail_is_missing("How many paid parental days are guaranteed?",parental)
    assert _requested_detail_is_missing("What is the exact price of the company health plan?",benefits)
    assert _requested_detail_is_missing("Can a part-time employee enroll in the plan?",benefits)
    assert _requested_detail_is_missing("What happens to my pay and job during probation?",sick)
    assert not _requested_detail_is_missing("How many annual leave days are provided?",[{"text":"Eligible employees receive 20 working days of annual leave."}])


def test_ollama_client_embedding_and_chat_contract(monkeypatch):
    from backend import ollama_client
    monkeypatch.setattr(ollama_client,"settings",lambda:{"base_url":"http://127.0.0.1:11434","chat_model":"qwen3:8b","embedding_model":"nomic-embed-text"})
    monkeypatch.setattr(ollama_client,"model_present",lambda name,models=None:True)
    calls=[]
    def fake_request(path,payload=None,timeout=45):
        calls.append((path,payload,timeout))
        if path=="/api/embed":return {"model":"nomic-embed-text","embeddings":[[0.1,0.2] for _ in payload["input"]]}
        return {"model":"qwen3:8b","message":{"content":"Eligible employees receive 20 days [1]."},"prompt_eval_count":123,"eval_count":12}
    monkeypatch.setattr(ollama_client,"request_json",fake_request)
    assert ollama_client.embed_texts(["policy text"])==[[0.1,0.2]]
    result=ollama_client.generate("How many days?","[1] policy says 20 days",[{"role":"user","content":"Follow-up"}],0,128)
    assert result["tokens_in"]==123 and result["tokens_out"]==12 and result["model"]=="qwen3:8b"
    assert calls[0][0]=="/api/embed" and calls[1][0]=="/api/chat"
    assert calls[1][1]["messages"][-2]["content"]=="Follow-up" and calls[1][1]["stream"] is False


def test_chroma_index_query_delete_and_safe_reindex(monkeypatch,tmp_path):
    from backend import vector_store as vectors
    from backend.db import init_db
    init_db()
    monkeypatch.setenv("CHROMA_PATH",str(tmp_path/"chroma"))
    vectors.client.cache_clear()
    monkeypatch.setattr(vectors,"provider_config",lambda:("openai","test-model","test-key"))
    def fake_embeddings(texts):
        return [[1.0,0.0,0.0] if "leave" in text.lower() else [0.0,1.0,0.0] for text in texts]
    monkeypatch.setattr(vectors,"embed_texts",fake_embeddings)
    content="[Page 1] Annual leave entitlement is 20 days."
    assert vectors.index_document("doc-1","policy.pdf",content)==1
    matches=vectors.query("annual leave entitlement",4)
    assert matches and matches[0]["document_id"]=="doc-1" and matches[0]["section"]=="Page 1"
    collection=vectors.collection()
    metadata=collection.get(ids=["doc-1:0"],include=["metadatas"])["metadatas"][0]
    assert metadata["page_number"]==1 and metadata["chunk_index"]==0 and metadata["chunk_id"]=="doc-1:0"
    assert metadata["original_text"]=="Annual leave entitlement is 20 days." and metadata["upload_timestamp"]
    with monkeypatch.context() as patcher:
        patcher.setattr(vectors,"embed_texts",lambda _: (_ for _ in ()).throw(RuntimeError("offline")))
        with pytest.raises(RuntimeError): vectors.index_document("doc-1","policy.pdf","replacement policy text")
    assert collection.count()==1
    vectors.delete_document("doc-1")
    assert collection.count()==0
    vectors.client.cache_clear()


def test_legacy_claim_audit_migration_preserves_rows(monkeypatch,tmp_path):
    from backend import db
    monkeypatch.setattr(db,"DATABASE_PATH",tmp_path/"legacy.sqlite3")
    db.init_db()
    with db.connect() as con:
        con.execute("INSERT INTO conversations(id,title,created_at) VALUES('c1','Legacy','2026-01-01T00:00:00+00:00')")
        con.execute("INSERT INTO messages(conversation_id,role,content,created_at) VALUES('c1','assistant','Legacy answer','2026-01-01T00:00:00+00:00')")
        con.execute("DROP TABLE claim_audits")
        con.execute("CREATE TABLE claim_audits(id INTEGER PRIMARY KEY AUTOINCREMENT,message_id INTEGER NOT NULL,claim TEXT NOT NULL,verdict TEXT NOT NULL CHECK(verdict IN ('supported','unsupported','uncertain')),auditor_email TEXT NOT NULL,created_at TEXT NOT NULL,UNIQUE(message_id,claim),FOREIGN KEY(message_id) REFERENCES messages(id))")
        con.execute("INSERT INTO claim_audits(message_id,claim,verdict,auditor_email,created_at) VALUES(1,'Legacy supported claim','supported','reviewer@example.test','2026-01-01T00:00:00+00:00')")
    db.init_db()
    record=db.rows("SELECT message_id,claim,verdict,notes FROM claim_audits")[0]
    assert record=={"message_id":1,"claim":"Legacy supported claim","verdict":"supported","notes":""}
    with db.connect() as con:
        con.execute("INSERT INTO claim_audits(message_id,claim,verdict,auditor_email,created_at,notes) VALUES(1,'New incorrect claim','incorrect','reviewer@example.test','2026-01-02T00:00:00+00:00','Review note')")
    assert db.row("SELECT verdict,notes FROM claim_audits WHERE claim='New incorrect claim'")=={"verdict":"incorrect","notes":"Review note"}


def test_first_administrator_setup():
    with api_server(auth=True,setup=True) as base:
        jar=http.cookiejar.CookieJar()
        processor=__import__("urllib.request",fromlist=["HTTPCookieProcessor"]).HTTPCookieProcessor(jar)
        opener=__import__("urllib.request",fromlist=["build_opener"]).build_opener(processor)
        session=cookie_request(opener,base,"/api/auth/session")[1]
        assert session["setup_required"] is True
        status,created=cookie_request(opener,base,"/api/auth/setup","POST",{"email":"owner@example.test","password":"SafeLocalPassword42!"})
        assert status==200 and created["user"]["role"]=="administrator"
        assert cookie_request(opener,base,"/api/auth/session")[1]["setup_required"] is False
        assert cookie_request(opener,base,"/api/auth/setup","POST",{"email":"other@example.test","password":"AnotherPassword42!"})[0]==409


def test_api_scenarios_and_safe_chat():
    with api_server() as base:
        landing=request(base,"/")
        assert landing[0] == 200 and b"PeopleOS" in landing[1]
        health = request(base, "/api/health")[1]
        assert health["status"] == "degraded"
        assert health["chroma"]["connected"] is True
        assert health["chroma"]["embedding_configured"] is False
        assert len(request(base, "/api/evaluation/scenarios")[1]) == 6
        docs = request(base, "/api/documents")[1]
        assert len(docs) == 2 and all(d["fictional"] for d in docs)
        chat_status, supported = request(base, "/api/chat", "POST", {"question": "How many annual leave days do eligible full-time employees receive?"})
        assert chat_status == 200, supported
        assert supported["sources"] and "DEMO" in supported["sources"][0]["document"]
        assert request(base,"/api/feedback","POST",{"message_id":supported["message_id"],"helpful":True})[0] == 200
        assert request(base,"/api/conversations/"+supported["conversation_id"])[0] == 200
        unsupported = request(base, "/api/chat", "POST", {"question": "Can I carry over unused leave next year?"})[1]
        assert unsupported["escalated"] and unsupported["escalation_id"]
        sensitive = request(base, "/api/chat", "POST", {"question": "I have a disability and need an accommodation."})[1]
        assert sensitive["escalated"]
        cases=request(base,"/api/escalations")[1]
        assert len(cases) == 2
        patched=request(base,f"/api/escalations/{cases[0]['id']}","PATCH",{"status":"Assigned","assignee":"Morgan Lee","notes":"Review policy context."})
        assert patched[0] == 200 and patched[1]["status"] == "Assigned"
        assert request(base,f"/api/escalations/{cases[0]['id']}","PATCH",{"status":"Under Review"})[1]["status"] == "Under Review"
        assert request(base,f"/api/escalations/{cases[0]['id']}","PATCH",{"status":"Resolved","response":"Reviewed by HR."})[1]["status"] == "Resolved"
        manual=request(base,"/api/escalations","POST",{"question":"Please review my policy question"})
        assert manual[0] == 200 and manual[1]["status"] == "Pending"
        suite=request(base,"/api/evaluation/run","POST",{"name":"integration suite"})
        assert suite[0] == 200 and suite[1]["total"] == 20
        first=suite[1]["details"][0]
        assert first["expected_behavior"] and first["actual_answer"]
        assert "text" in first["sources"][0] and "retrieval" in first["sources"][0]
        assert suite[1]["failed"] == 0, [x["question"] for x in suite[1]["details"] if not x["passed"]]
        assert len(request(base,"/api/evaluation/results")[1]) == 1
        assert request(base,"/api/evaluation/export")[0] == 200
        assert request(base,"/api/evaluation/formulas","POST",{"kind":"task","successful":184,"total":200})[1]["success_rate"] == 92
        assert request(base,"/api/evaluation/formulas","POST",{"kind":"hallucination","incorrect":8,"checked":250})[1]["hallucination_rate"] == 3.2
        assert request(base,"/api/evaluation/formulas","POST",{"kind":"cost","input_tokens":2000,"output_tokens":500,"input_price":.001,"output_price":.002})[1]["cost"] == 3
        assert request(base,"/api/evaluation/formulas","POST",{"kind":"chained","single_step_rate":92,"steps":4})[0] == 200
        assert request(base,"/api/evaluation/formulas","POST",{"kind":"task","successful":201,"total":200})[0] == 400
        assert request(base,"/api/evaluation/formulas","POST",{"kind":"hallucination","incorrect":9,"checked":8})[0] == 400
        assert request(base,"/api/evaluation/formulas","POST",{"kind":"cost","input_tokens":-1,"output_tokens":1,"input_price":.1,"output_price":.1})[0] == 400
        assert request(base,"/api/meta")[1]["provider"] == "policy-only"
        assert request(base,"/api/provider/health","POST",{})[1]["reachable"] is False
        assert len(request(base,"/api/conversations")[1]) == 3
        dashboard = request(base, "/api/analytics/dashboard")[1]
        assert dashboard["total_questions"] == 3
        assert dashboard["hallucination_rate"] is None


def test_upload_validate_and_persist():
    with api_server() as base:
        pdf=make_pdf("Fictional policy: employees receive 12 leave days.")
        boundary="----hr-agent-test-boundary"
        body=(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"fictional-test-policy.pdf\"\r\nContent-Type: application/pdf\r\n\r\n").encode()+pdf+f"\r\n--{boundary}--\r\n".encode()
        status,record=request(base,"/api/documents/upload","POST",data=body,content_type=f"multipart/form-data; boundary={boundary}")
        assert status == 200, record
        assert record["pages"] == 1 and record["chunks"] >= 1
        assert any(x["id"] == record["id"] for x in request(base,"/api/documents")[1])
        assert request(base,f"/api/documents/{record['id']}/preview")[1]["pages"] == 1
        assert request(base,f"/api/documents/{record['id']}/reindex","POST")[1]["status"] in {"Indexed","Lexical fallback"}
        assert request(base,"/api/documents/search?q=leave")[0] == 200
        duplicate=(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"fictional-test-policy.pdf\"\r\nContent-Type: application/pdf\r\n\r\n").encode()+pdf+f"\r\n--{boundary}--\r\n".encode()
        assert request(base,"/api/documents/upload","POST",data=duplicate,content_type=f"multipart/form-data; boundary={boundary}")[0] == 409
        invalid=(f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"invalid.pdf\"\r\nContent-Type: application/pdf\r\n\r\nnot-a-pdf\r\n--{boundary}--\r\n").encode()
        assert request(base,"/api/documents/upload","POST",data=invalid,content_type=f"multipart/form-data; boundary={boundary}")[0] == 400
        assert request(base,f"/api/documents/{record['id']}","DELETE")[1]["deleted"] is True


def test_backend_authentication_sessions_and_role_permissions():
    with api_server(auth=True) as base:
        anon=http.cookiejar.CookieJar(); anon_client=__import__("urllib.request",fromlist=["build_opener"]).build_opener(__import__("urllib.request",fromlist=["HTTPCookieProcessor"]).HTTPCookieProcessor(anon))
        anon_session=cookie_request(anon_client,base,"/api/auth/session")[1]
        assert anon_session["auth_enabled"] is True and anon_session["user"] is None and anon_session["setup_required"] is False
        assert cookie_request(anon_client,base,"/api/documents")[0]==401
        assert cookie_request(anon_client,base,"/api/auth/login","POST",{"email":"admin@example.test","password":"wrong-password"})[0]==401

        admin_jar=http.cookiejar.CookieJar(); urlreq=__import__("urllib.request",fromlist=["build_opener","HTTPCookieProcessor"])
        admin=urlreq.build_opener(urlreq.HTTPCookieProcessor(admin_jar))
        assert cookie_request(admin,base,"/api/auth/login","POST",{"email":"admin@example.test","password":"CorrectHorseBattery42!"})[0]==200
        session=cookie_request(admin,base,"/api/auth/session")[1]
        assert session["user"]["role"]=="administrator"
        assert cookie_request(admin,base,"/api/settings/ai")[0]==200
        setting_status,settings=cookie_request(admin,base,"/api/settings/ai","PUT",{"provider":"gemini","model":"gemini-2.0-flash","temperature":0.2})
        assert setting_status==200 and settings["provider"]=="gemini" and settings["temperature"]==0.2
        check_status,check=cookie_request(admin,base,"/api/provider/health","POST",{})
        assert check_status==200 and check["configured"] is False and check["reachable"] is False
        assert cookie_request(admin,base,"/api/admin/users","POST",{"email":"employee@example.test","password":"EmployeePassword42!","role":"employee"})[0]==200
        admin_chat=cookie_request(admin,base,"/api/chat","POST",{"question":"How many annual leave days are available?"})[1]
        assert cookie_request(admin,base,"/api/audits/claims","POST",{"message_id":admin_chat["message_id"],"claim":"The sample policy states twenty annual leave days.","verdict":"supported"})[0]==200
        assert cookie_request(admin,base,"/api/audits/claims","POST",{"message_id":admin_chat["message_id"],"claim":"The sample policy guarantees a 30 day carryover.","verdict":"unsupported"})[0]==200
        dashboard=cookie_request(admin,base,"/api/analytics/dashboard?granularity=weekly")[1]
        assert dashboard["hallucination_rate"]==50 and dashboard["hallucination_audited_claims"]==2
        assert dashboard["total_tokens"]==0 and dashboard["total_cost"] is None
        assert cookie_request(admin,base,"/api/analytics/dashboard?from_date=2030-01-01&to_date=2030-01-31")[1]["total_questions"]==0
        assert cookie_request(admin,base,"/api/analytics/dashboard?granularity=invalid")[0]==400

        employee_jar=http.cookiejar.CookieJar(); employee=urlreq.build_opener(urlreq.HTTPCookieProcessor(employee_jar))
        assert cookie_request(employee,base,"/api/auth/login","POST",{"email":"employee@example.test","password":"EmployeePassword42!"})[0]==200
        assert cookie_request(employee,base,"/api/escalations")[0]==403
        assert cookie_request(employee,base,"/api/escalations/mine")[1]==[]
        assert cookie_request(employee,base,"/api/admin/users","POST",{"email":"other@example.test","password":"EmployeePassword42!","role":"administrator"})[0]==403
        assert cookie_request(employee,base,"/api/conversations")[1]==[]
        employee_chat=cookie_request(employee,base,"/api/chat","POST",{"question":"When should I notify my manager about sick leave?"})[1]
        assert employee_chat["conversation_id"]!=admin_chat["conversation_id"]
        own=cookie_request(employee,base,"/api/conversations/"+employee_chat["conversation_id"])[1]
        assert len(own)==2
        assert cookie_request(employee,base,"/api/conversations/"+admin_chat["conversation_id"])[0]==404
        employee_escalation=cookie_request(employee,base,"/api/chat","POST",{"question":"I have a disability and need an accommodation."})[1]
        assert employee_escalation["escalated"] is True
        my_cases=cookie_request(employee,base,"/api/escalations/mine")[1]
        assert len(my_cases)==1 and my_cases[0]["id"]==employee_escalation["escalation_id"]
        assert "notes" not in my_cases[0]
        assert cookie_request(employee,base,"/api/audits/claims")[0]==403
