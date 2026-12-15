import sys
from pathlib import Path

# Add repository root to Python path so app.py, graph.py, and tools.py import cleanly
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import app
