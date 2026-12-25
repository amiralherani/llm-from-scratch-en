"""The CH37 environment: check the installed versions, with no automatic install or network connection."""
from __future__ import annotations
import argparse
from importlib.metadata import version
from pathlib import Path
import json
import platform
import re
import sys
import sysconfig

ROOT=Path(__file__).resolve().parents[1]
LOCK=ROOT/"configs/capstone/requirements-cpu-linux-py312.lock"


def check_environment():
    if sys.version_info[:2] != (3,12) or platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("CH37 locked wheel profile: CPython 3.12 Linux x86_64")
    if sys.prefix == sys.base_prefix:
        raise RuntimeError("use an isolated virtual environment")
    dependencies={}
    for line in LOCK.read_text(encoding="utf8").splitlines():
        if not line or line.startswith("#"):
            continue
        m=re.fullmatch(r"([a-z0-9_]+)==([^ ]+) --hash=sha256:([a-f0-9]{64})",line)
        if not m:
            raise RuntimeError("invalid lock entry")
        name,want,_=m.groups()
        got=version(name)
        if name in dependencies or got!=want:
            raise RuntimeError(f"dependency mismatch: {name} expected {want}, found {got}")
        dependencies[name]=got
    import torch
    from arabic_llm import tokenizer
    if torch.__version__!="2.5.1+cpu" or torch.version.cuda is not None:
        raise RuntimeError("expected tested CPU torch wheel")
    if not Path(torch.__file__).resolve().is_relative_to(Path(sysconfig.get_path("purelib")).resolve()):
        raise RuntimeError("torch did not resolve inside venv")
    if Path(tokenizer.__file__).resolve()!=ROOT/"src/arabic_llm/tokenizer.py":
        raise RuntimeError("import did not resolve from this extracted repository")
    return {"chapter":37,"status":"PASS","python":platform.python_version(),
            "platform":platform.system(),"machine":platform.machine(),
            "torch":torch.__version__,"torch_cuda_build":torch.version.cuda,
            "cuda_available":torch.cuda.is_available(),
            "venv_isolated_prefix":True,"dependency_versions":dependencies,
            "local_project_import":True,
            "notes":"Version/profile check; hashes enforced during offline pip installation, not inferred from installed metadata."}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path)
    a=p.parse_args()
    report=check_environment()
    payload=json.dumps(report,ensure_ascii=False,indent=2,sort_keys=True)+"\n"
    if a.output:
        with a.output.open("x",encoding="utf8") as f: f.write(payload)
    print(payload,end="")
