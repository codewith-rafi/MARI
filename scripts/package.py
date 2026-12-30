"""Build the download for another computer: ``uv run python scripts/package.py DIRECTORY BENCHMARK_DIR``.

``mari-platform.zip`` holds the committed source, the built interface, the benchmark, and the parser's text for each
paper, so that the other computer needs neither Node.js nor MinerU. ``mari-papers-1.zip`` and ``mari-papers-2.zip`` hold
the original PDFs and XML files, in two parts because some places refuse files over 500 MB. All three unpack into one
folder. They never contain .env. Do not publish them: the licences of many papers forbid changed copies.
"""

from __future__ import annotations

import io
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ("dev.jsonl", "test.jsonl", "annotations.jsonl", "README.md")


def pack_papers(directory: Path) -> None:
    corpus = ROOT / "data" / "corpus"
    parts: list[list[Path]] = [[], []]
    sizes = [0, 0]
    for path in sorted([*corpus.glob("pdf/*.pdf"), *corpus.glob("xml/*.xml")], key=lambda p: -p.stat().st_size):
        smaller = sizes.index(min(sizes))
        parts[smaller].append(path)
        sizes[smaller] += path.stat().st_size
    for number, paths in enumerate(parts, 1):
        target = directory / f"mari-papers-{number}.zip"
        with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as package:
            for path in sorted(paths):
                package.write(path, f"mari/data/corpus/{path.relative_to(corpus).as_posix()}")
        print(f"{target}: {target.stat().st_size / 1e6:.0f} MB, {len(paths)} files")


def main() -> int:
    directory, benchmark = Path(sys.argv[1]), Path(sys.argv[2])
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / "mari-platform.zip"
    if subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True).stdout.strip():
        print("Commit first: the package holds only committed source.")
        return 1
    source = subprocess.run(
        ["git", "archive", "--format=zip", "HEAD"], cwd=ROOT, capture_output=True, check=True
    ).stdout
    site = ROOT / "frontend" / "dist"
    archives = sorted((ROOT / "data" / "papers").glob("*/mineru.zip"))
    if not (site / "index.html").is_file() or not archives:
        print("Build the interface and ingest the papers first.")
        return 1
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as package:
        with zipfile.ZipFile(io.BytesIO(source)) as committed:
            for entry in committed.infolist():
                if not entry.is_dir():
                    package.writestr(f"mari/{entry.filename}", committed.read(entry))
        for path in sorted(site.rglob("*")):
            if path.is_file():
                package.write(path, f"mari/frontend/dist/{path.relative_to(site).as_posix()}")
        for name in BENCHMARK:
            package.write(benchmark / name, f"mari/data/benchmark/{name}")
        for archive in archives:
            smaller = io.BytesIO()  # the ingestion reads only this one file of the parser's output
            with zipfile.ZipFile(archive) as full, zipfile.ZipFile(smaller, "w", zipfile.ZIP_DEFLATED) as kept:
                kept.writestr("middle_json.json", full.read("middle_json.json"))
            package.writestr(f"mari/data/papers/{archive.parent.name}/mineru.zip", smaller.getvalue())
    print(f"{target}: {target.stat().st_size / 1e6:.0f} MB, {len(archives)} papers")
    pack_papers(directory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
