"""Check a candidate submission locally. No GPU or network required."""
import json
import subprocess
from pathlib import Path

from experiments.readme_results import table, timeline
from practice.common import ROOT
from practice.validate import validate

REQUIRED = ("README.md", "submission.py", "requirements.txt", "report.pdf", "results/practice.json")


def check_files(root: Path):
    problems = [f"Missing {name}" for name in REQUIRED if not (root / name).is_file()]
    pdf = root / "report.pdf"
    if pdf.is_file():
        with pdf.open("rb") as f:
            if f.read(5) != b"%PDF-":
                problems.append("report.pdf does not have a PDF header")
    raw = root / "results/practice.json"
    if raw.is_file():
        try:
            data = json.loads(raw.read_text(encoding="utf-8"))
            validate(data)
            readme = (root / "README.md").read_text(encoding="utf-8")
            chart = (root / "docs/timeline.svg").read_text(encoding="utf-8")
            if table(data) not in readme or "**Historical run.**" in readme or chart != timeline(data):
                problems.append("Refresh the README and timeline with python -m experiments.readme_results")
        except (ValueError, KeyError, IndexError, TypeError, OSError) as error:
            problems.append(f"Public evidence check failed: {error}")
    paired = root / "results/fairness-t4.json"
    if paired.is_file():
        from experiments.fairness import verify
        try:
            verify(json.loads(paired.read_text(encoding="utf-8")))
        except (ValueError, KeyError, IndexError, TypeError, OSError) as error:
            problems.append(f"Scheduler comparison check failed: {error}")
    return problems


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()


def main():
    problems = check_files(ROOT)
    try:
        commit = git("rev-parse", "HEAD")
        tracked = set(git("ls-tree", "-r", "--name-only", "HEAD").splitlines())
        for name in REQUIRED:
            if (ROOT / name).is_file() and name not in tracked:
                problems.append(f"Missing from commit: {name}")
        if git("status", "--porcelain"):
            problems.append("Working tree has changes. Review and commit the submission files.")
    except (OSError, subprocess.CalledProcessError):
        problems.append("Run from the Git checkout of the submitted project")
    for issue in problems:
        print("BLOCKED", issue)
    if problems:
        raise SystemExit(1)
    print("Local file checks passed for", commit)
    print("Manually verify the team-written report has 3-5 pages and the public repository exposes this SHA.")


if __name__ == "__main__":
    main()
