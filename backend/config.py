import os
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DATA_DIR = ROOT / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
DATA_DIR.mkdir(exist_ok=True)
UPLOAD_DIR.mkdir(exist_ok=True)
DATABASE_PATH = Path(os.getenv("DATABASE_PATH", str(DATA_DIR / "hr_agent.sqlite3")))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "15"))
