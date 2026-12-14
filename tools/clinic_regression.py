"""Run three fresh clinic reconstructions and score their photo-based meshes."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from recon.config import Settings
from tools.check_v9_inputs import inventory, MANIFEST, ROOT
from tools.clinic_acceptance import read, run


def reconstruct(raw, mesh, images, config):
    from recon.pipeline import ReconstructionPipeline

    raw.mkdir()
    settings = Settings(image_dir=images, output_root=raw, **config)
    (raw / "settings.json").write_text(
        json.dumps(vars(settings), ensure_ascii=False, default=str, indent=2),
        encoding="utf8",
    )
    ReconstructionPipeline(settings, on_log=print).run()
    cloud, = raw.glob("*/openmvs/dense.npz")
    mesh.mkdir()
    subprocess.run([
        sys.executable, "-X", "utf8", "-u", "tools/remesh_lod2.py",
        "--cloud", cloud, "--source-run", cloud.parent.parent,
        "--output-root", mesh, "--name-prefix", "clinic",
        "--windows-from-photo", "--doors-from-photo",
        "--door-debug-dir", mesh / "doors", "--log", mesh / "gui.log",
    ], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    root = parser.parse_args().output.resolve()
    images = ROOT / "三维建模" / "校医院"
    if inventory(images) != read(MANIFEST)["datasets"]["校医院"]:
        raise SystemExit("校医院原图指纹与基线不一致")
    root.mkdir(parents=True, exist_ok=False)
    folders = ["mesh1", "mesh2", "mesh3"]
    for number, folder in enumerate(folders, 1):
        config = read(ROOT / "docs/clinic_settings.json")
        reconstruct(root / f"raw{number}", root / folder, images, config)
    return 0 if run(root, folders) else 1


if __name__ == "__main__":
    raise SystemExit(main())
