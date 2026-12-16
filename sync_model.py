"""Copy the latest model (with your final LLM labels) from the Task 1-4 code folder into the GUI.

Usage (from the gui folder):
    python sync_model.py ../code
Then commit + push model/ksom_model.json; Streamlit Cloud redeploys automatically.
"""
import shutil
import sys
from pathlib import Path

src_dir = Path(sys.argv[1] if len(sys.argv) > 1 else "../code")
here = Path(__file__).parent
for rel in ["model/ksom_model.json", "hs_model.py"]:
    shutil.copy2(src_dir / rel, here / rel)
    print("copied", src_dir / rel, "->", here / rel)
