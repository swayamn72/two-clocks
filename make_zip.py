"""Pack the source for a Colab upload: python make_zip.py"""
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FILES = ["README.md", "submission.py", "requirements.txt", "colab_t4.ipynb",
         "results/practice.json", "results/generalization.json", "results/sensitivity.json",
         "results/synthetic-t4.json", "results/fairness-simulation.json", "results/fairness-t4.json",
         "docs/timeline.svg", "docs/rehearsal.md", "experiments/view_trace.html"]
for pattern in ("twoclocks/*.py", "practice/*.py", "experiments/*.py", "tests/*.py",
                "kit/*.json", "kit/benchmark/*.txt", "kit/benchmark/*.py"):
    FILES.extend(p.relative_to(ROOT).as_posix() for p in ROOT.glob(pattern))
with zipfile.ZipFile(ROOT / "two-clocks.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for name in sorted(FILES):
        z.write(ROOT / name, name)
print("wrote", ROOT / "two-clocks.zip")
