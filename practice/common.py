"""Load the pinned target and the tokenized public fixtures."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
TARGET = "Qwen/Qwen2.5-1.5B"
REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def engine_sha256():
    """Identifies the engine source, so results can be matched to the code."""
    digest = hashlib.sha256()
    for path in [ROOT / "submission.py", *sorted((ROOT / "twoclocks").glob("*.py"))]:
        digest.update(path.name.encode() + b"\0" + path.read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def benchmark_sha256():
    """Cover the replay code and published inputs as well as the adapter."""
    digest = hashlib.sha256(engine_sha256().encode())
    for name in ("practice/common.py", "practice/run.py", "practice/replay.py",
                 "practice/reference.py", "kit/public-workloads.json", "kit/public-oracle.json",
                 "kit/benchmark/prepare_inputs.py"):
        digest.update(name.encode() + b"\0" + (ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def load_context(device="cuda"):
    import torch
    from transformers import Qwen2ForCausalLM
    model = Qwen2ForCausalLM.from_pretrained(
        TARGET, revision=REVISION, dtype=torch.float16, attn_implementation="sdpa")
    model = model.to(device).eval()
    return SimpleNamespace(target=model, device=device,
                           eos_id=model.config.eos_token_id, max_active=8)


def load_inputs(refresh=False):
    path = ROOT / "public-inputs.json"
    if refresh or not path.exists():
        subprocess.run([sys.executable, str(ROOT / "kit/benchmark/prepare_inputs.py"),
                        "--out", str(path)], check=True)
    return json.loads(path.read_text(encoding="utf-8"))
