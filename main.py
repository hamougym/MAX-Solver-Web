import os, time, threading, uuid
from typing import Dict, Any
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import _ui_sync_rt

app = FastAPI(title="MAX Solver Web")
app.mount("/static", StaticFiles(directory="static"), name="static")

TASKS: Dict[str, Dict[str, Any]] = {}
LOCK = threading.Lock()
PLATFORMS = {"js", "python", "js_en", "py_en", "spx", "spx_en"}

class StartRequest(BaseModel):
    platform: str
    login_id: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=300)

class MemoryBot:
    def __init__(self, task): self.task = task
    def edit_message_text(self, text, chat_id, message_id, **kwargs):
        with LOCK:
            self.task["message"] = text
            self.task["updated"] = time.time()
    def edit_message_caption(self, caption, chat_id, message_id, **kwargs):
        return self.edit_message_text(caption, chat_id, message_id, **kwargs)
    def send_message(self, chat_id, text, **kwargs):
        with LOCK:
            self.task["message"] = text
            self.task["updated"] = time.time()

def run_task(task_id, req):
    task = TASKS[task_id]
    users = {1: {"platform": req.platform, "running": True, "paused": False, "stopped": False}}
    db = {"success": 0, "failed": 0, "credits": {}}
    bot = MemoryBot(task)
    def noop(*a, **k): return None
    def wait_pause(cid):
        while users.get(cid, {}).get("paused") and not users.get(cid, {}).get("stopped"):
            time.sleep(.5)
    ctx = {
        "bot": bot, "USERS": users, "DB": db, "save_db": noop,
        "card": lambda title, lines: title + "\n" + "\n".join(lines),
        "make_bar": lambda pct: f"{pct}%",
        "fmt_dur": lambda sec: f"{int(sec)} ثانية",
        "wait_if_paused": wait_pause, "control_markup": noop,
        "result_markup": noop, "back_markup": noop,
        "WRONG_LOGIN_TEXT": "تعذر تسجيل الدخول. راجع بيانات الدخول.",
        "OWNER_ID": -1, "OWNER_USERNAME": "",
        "QUREO_BASE": "https://me-tp.qureo.education",
        "QUREO_PORTAL": "https://me-portal.qureo.education",
        "BASE": "https://egy.app.spx-learning-square.com",
        "SUBJECT": 7, "SPX_SUBJECT_EN": 3,
        "cid": 1, "msg_id": 1, "login_id": req.login_id,
        "password": req.password, "platform": req.platform,
    }
    try:
        report = _ui_sync_rt.run_ui_sync(ctx)
        with LOCK:
            task["status"] = "completed" if report.get("ok") else "finished_with_notes"
            task["report"] = report
            task["message"] = task.get("message") or "انتهت العملية."
    except Exception:
        with LOCK:
            task["status"] = "error"
            task["message"] = "حدث خطأ أثناء التنفيذ. راجع سجلات الاستضافة."
    finally:
        # Keep credentials out of task state; request object is released after this function.
        req.password = ""

@app.get("/", response_class=HTMLResponse)
def home():
    return FileResponse("static/index.html")

@app.post("/api/start")
def start(req: StartRequest):
    if req.platform not in PLATFORMS:
        raise HTTPException(400, "اختيار المنصة غير صحيح")
    task_id = uuid.uuid4().hex
    with LOCK:
        TASKS[task_id] = {"status":"running", "message":"بدأ تجهيز العملية...", "updated":time.time()}
    threading.Thread(target=run_task, args=(task_id, req), daemon=True).start()
    return {"task_id": task_id}

@app.get("/api/status/{task_id}")
def status(task_id: str):
    with LOCK:
        task = TASKS.get(task_id)
        if not task: raise HTTPException(404, "العملية غير موجودة")
        return {k:v for k,v in task.items() if k != "report"} | {"report": task.get("report")}

@app.get("/health")
def health(): return {"ok": True}
