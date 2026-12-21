"""Import an existing successful run without retraining or changing its source."""
import hashlib
import json
import shutil
from pathlib import Path
from .config import ROOT, LABELS, PIPELINE_VERSION

NOTEBOOK = Path("notebooks/DeepEmotion_Final_Project.ipynb")

def sha256(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda:f.read(1024*1024),b""):
            h.update(block)
    return h.hexdigest()

def import_run(source, destination=ROOT):
    """Copy artifacts/results/data and executed notebook from the original project."""
    source=Path(source).expanduser().resolve()
    destination=Path(destination).expanduser().resolve()
    if source==destination:
        raise ValueError("Source is already the current project. Run main.py app.")
    if not (source/"main.py").is_file() and (source/"DeepEmotion"/"main.py").is_file():
        source=source/"DeepEmotion"
    if source==destination or source in destination.parents or destination in source.parents:
        raise ValueError("Source and destination must be separate project folders.")
    needed=["artifacts/selected/model.keras","artifacts/selected/preprocessing.json",
            "artifacts/selected/selection.json","results/test_metrics.json",
            "results/validation_comparison.csv"]
    missing=[name for name in needed if not (source/name).is_file()]
    if missing:
        raise FileNotFoundError(f"Original completed run not found at {source}. Missing: {', '.join(missing)}")
    prep=json.loads((source/needed[1]).read_text(encoding="utf-8"))
    if prep.get("labels")!=LABELS or prep.get("pipeline_version")!=PIPELINE_VERSION:
        raise ValueError("Original preprocessing is incompatible with this project.")
    candidates=[]
    for folder in ("artifacts","results","data"):
        for p in sorted((source/folder).rglob("*")):
            if p.is_file() and p.name!=".gitkeep" and not p.is_symlink():
                candidates.append(p.relative_to(source))
    # Preserve an already-executed notebook; do not overwrite another executed revision.
    if (source/NOTEBOOK).is_file():
        incoming=json.loads((source/NOTEBOOK).read_text(encoding="utf-8"))
        if any(c.get("outputs") or c.get("execution_count") is not None for c in incoming.get("cells",[]) if c.get("cell_type")=="code"):
            candidates.append(NOTEBOOK)
    planned=[]
    for rel in candidates:
        src=source/rel; dest=destination/rel
        if dest.exists():
            if dest.is_file() and sha256(src)==sha256(dest):
                continue
            if rel==NOTEBOOK and dest.is_file():
                existing=json.loads(dest.read_text(encoding="utf-8"))
                if not any(c.get("outputs") or c.get("execution_count") is not None for c in existing.get("cells",[]) if c.get("cell_type")=="code"):
                    planned.append(rel);continue
            raise FileExistsError(f"Different destination file already exists: {dest}. No files copied; preserve your current run.")
        planned.append(rel)
    copied=0
    for rel in planned:
        src=source/rel; dest=destination/rel
        dest.parent.mkdir(parents=True,exist_ok=True)
        temporary=dest.with_name(dest.name+".import-tmp")
        shutil.copy2(src, temporary)
        if sha256(src)!=sha256(temporary):
            temporary.unlink(missing_ok=True)
            raise IOError(f"Copy verification failed: {rel}")
        temporary.replace(dest)
        copied+=1
    print(f"Imported {copied} files from {source}. Verified identical bytes. No training was run.")
    return copied
