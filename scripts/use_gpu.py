"""Switch this computer to the NVIDIA build of PyTorch: ``uv run python scripts/use_gpu.py``.

Only Windows needs this. The PyTorch package on PyPI uses the graphics card on Linux but has no GPU support on Windows,
so this script adds PyTorch's own package index for Windows to ``pyproject.toml`` and installs from it (a few GB).
If anything fails, both project files are put back.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "pytorch-gpu"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", default="https://download.pytorch.org/whl/cu132", help="PyTorch package index")
    index = parser.parse_args().index
    project, lock = ROOT / "pyproject.toml", ROOT / "uv.lock"
    before = {path: path.read_bytes() for path in (project, lock)}
    text = before[project].decode("utf-8")
    if NAME in text:
        print("The GPU build is already configured. Checking it.")
    elif "[tool.uv" in text:
        print("pyproject.toml already has uv settings. Add the index by hand, see docs/RETRIEVAL_AND_GRAPH.md.")
        return 1
    else:
        text += (
            f'\n[[tool.uv.index]]\nname = "{NAME}"\nurl = "{index}"\nexplicit = true\n'
            f'\n[tool.uv.sources]\ntorch = [{{ index = "{NAME}", marker = "sys_platform == \'win32\'" }}]\n'
        )
        project.write_text(text, encoding="utf-8", newline="\n")
        for command in (["uv", "lock"], ["uv", "sync"]):
            if subprocess.run(command, cwd=ROOT).returncode:
                for path, content in before.items():
                    path.write_bytes(content)
                print("\nThat did not work, so nothing was changed. The models will run on the processor, slowly.")
                return 1
    check = "import torch; print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
    found = subprocess.run([sys.executable, "-c", check], capture_output=True, text=True).stdout.strip()
    print(f"PyTorch can use: {found}" if found else "PyTorch does not see an NVIDIA card. Update its driver and retry.")
    return 0 if found else 1


if __name__ == "__main__":
    raise SystemExit(main())
