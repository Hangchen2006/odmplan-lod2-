"""Read-only V9 input and V8 reference check. Run from the repository root."""
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "docs/v9_inputs.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(folder):
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in (".jpg", ".jpeg") and p.is_file())
    rows = [f"{digest(p)}  {p.name}\n" for p in files]
    return {"images": len(rows), "sha256": hashlib.sha256("".join(rows).encode()).hexdigest()}


def main():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    errors = []
    archive = ROOT / "output/factory_v8.zip"
    if not archive.is_file() or digest(archive) != manifest["factory_v8.zip"]:
        errors.append("V8 对照包缺失或内容已变化")
    else:
        with ZipFile(archive) as z:
            for member in z.infolist():
                if member.is_dir():
                    continue
                path = archive.parent / member.filename
                if not path.is_file() or path.read_bytes() != z.read(member):
                    errors.append(f"对照文件缺失或已变化 {member.filename}")
    for name, expected in manifest["datasets"].items():
        folder = ROOT / "三维建模" / name
        if not folder.is_dir() or inventory(folder) != expected:
            errors.append(f"原图目录缺失或内容已变化 {name}")
        else:
            print(name, expected["images"])
    if errors:
        raise SystemExit("\n".join(errors))
    print("V8 对照包、解压文件和三套原图一致。此检查不评定建模效果。")


if __name__ == "__main__":
    main()
