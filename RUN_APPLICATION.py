import os
import sys
import subprocess
import time
import webbrowser
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
python_executable = BASE_DIR / ".venv" / "bin" / "python"
if not python_executable.exists():
    python_executable = Path(sys.executable)

print("=" * 70)
print("     STARTING AI CANCER DETECTION PLATFORM (FULL STACK)")
print("=" * 70)

# 1. Start Backend FastAPI Server
backend_dir = BASE_DIR / "backend"
print("\n[1/2] Starting FastAPI Backend on http://127.0.0.1:8000 ...")
backend_process = subprocess.Popen(
    [str(python_executable), "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000", "--reload"],
    cwd=str(backend_dir)
)

# 2. Start Frontend Vite Dev Server
frontend_dir = BASE_DIR / "frontend"
print("[2/2] Starting React Vite Frontend on http://localhost:5173 ...")
frontend_process = subprocess.Popen(
    ["npm.cmd" if os.name == "nt" else "npm", "run", "dev"],
    cwd=str(frontend_dir)
)

time.sleep(3)
print("\n" + "=" * 70)
print("PLATFORM OPERATIONAL!")
print("   - API Docs:   http://127.0.0.1:8000/docs")
print("   - Web UI:     http://localhost:5173")
print("=" * 70)

try:
    webbrowser.open("http://localhost:5173")
    backend_process.wait()
    frontend_process.wait()
except KeyboardInterrupt:
    print("\nShutting down platform servers...")
    backend_process.terminate()
    frontend_process.terminate()
