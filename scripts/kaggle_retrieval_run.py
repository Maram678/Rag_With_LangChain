"""Retrieval run used for the README results, executed as a Kaggle CPU script kernel.

It clones the repository, downloads the PDF of Dive into Deep Learning, checks that it is
the recorded build, runs the tests, builds an index and measures the retrieval hit rate.
Embedding the whole book takes hours on CPU, so the work is split into two kernels that
run at the same time, chosen with RUN_PART:

- overlap0: the documented config (headline, MMR with k = 2) and the labelled k and
  search-type comparisons on the same index;
- overlap200: the same comparisons on an index built with 200 characters of overlap.

Results go to /kaggle/working/results. No chat model is called and no API key is used.
"""

import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone

BRANCH = os.environ.get("RUN_BRANCH", "results-update")
PART = os.environ.get("RUN_PART", "overlap0")
PDF_URL = "https://d2l.ai/d2l-en.pdf"
PDF_SHA256 = "05622e4e874eb4027f6ea690269c8e0d64f72db75067b7978eb09676e183b9df"
WORK = "/kaggle/working"
REPO = "/kaggle/tmp/repo"
OUT = f"{WORK}/results"
PY = sys.executable
KS = (1, 2, 4, 8)

commands = []


def run(cmd, log=None):
    """Run a shell command in the repository, echo it and optionally tee its output."""
    print(f"$ {cmd}", flush=True)
    start = time.time()
    proc = subprocess.run(cmd, check=False, shell=True, cwd=REPO, text=True, capture_output=True)
    print(proc.stdout[-4000:], proc.stderr[-4000:], sep="\n", flush=True)
    seconds = round(time.time() - start, 1)
    commands.append({"command": cmd, "seconds": seconds, "returncode": proc.returncode})
    if log:
        with open(f"{OUT}/{log}", "w", encoding="utf-8") as handle:
            handle.write(proc.stdout)
    if proc.returncode != 0:
        raise SystemExit(f"command failed: {cmd}")
    return proc.stdout


def evaluate(config, k, name):
    run(
        f"{PY} -m pdf_rag.evaluate --config {config} --questions eval/questions.json "
        f"--k {k} --output {OUT}/{name}.json",
        log=f"{name}.log",
    )


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs("/kaggle/tmp", exist_ok=True)
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    subprocess.run(
        f"git clone -b {BRANCH} https://github.com/Maram678/Rag_With_LangChain {REPO}",
        shell=True,
        check=True,
    )
    commit = run("git rev-parse HEAD").strip()
    run(f"{PY} -m pip install -q -e '.[dev]'")
    versions = run(
        f"{PY} -m pip freeze | grep -i -E '^(langchain|chromadb|fastembed|onnxruntime|pypdf)'"
    )
    run(f"mkdir -p data && curl -sSL -o data/document.pdf {PDF_URL}")
    with open(f"{REPO}/data/document.pdf", "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    if digest != PDF_SHA256:
        raise SystemExit(f"PDF build differs from the recorded one: {digest}")
    run(f"{PY} -m pytest -q", log=f"pytest_{PART}.log")

    if PART == "overlap0":
        # Headline: documented config (MMR, k = 2, no overlap, every page).
        run(f"{PY} -m pdf_rag.ingest --config configs/default.yaml", log="ingest_default.log")
        evaluate("configs/default.yaml", 2, "default_mmr_k2")
        # Labelled comparisons on the same index.
        for k in KS:
            if k != 2:
                evaluate("configs/default.yaml", k, f"overlap0_mmr_k{k}")
            evaluate("eval/configs/similarity.yaml", k, f"overlap0_similarity_k{k}")
    elif PART == "overlap200":
        # Labelled comparisons with 200 characters of overlap (separate index).
        run(
            f"{PY} -m pdf_rag.ingest --config eval/configs/overlap200_mmr.yaml",
            log="ingest_overlap200.log",
        )
        for k in KS:
            evaluate("eval/configs/overlap200_mmr.yaml", k, f"overlap200_mmr_k{k}")
            evaluate("eval/configs/overlap200_similarity.yaml", k, f"overlap200_similarity_k{k}")
    else:
        raise SystemExit(f"unknown RUN_PART {PART!r}")

    info = {
        "started_utc": started,
        "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "part": PART,
        "where": f"Kaggle CPU script kernel maramkhalid67/pf-rag-langchain-{PART}",
        "repository_commit": commit,
        "pdf_url": PDF_URL,
        "pdf_sha256": digest,
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "packages": versions.split(),
        "commands": commands,
    }
    with open(f"{OUT}/run_info_{PART}.json", "w", encoding="utf-8") as handle:
        json.dump(info, handle, indent=2)
    shutil.rmtree(REPO, ignore_errors=True)


if __name__ == "__main__":
    main()
