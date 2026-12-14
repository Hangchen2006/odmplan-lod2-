"""Exercise the production industrial mesh route from a registered dense survey."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from recon.config import Settings
from recon.large_roof import detect_industrial_buildings
from recon.lod_buildings import run_mesh
from recon.pipeline import write_viewer_data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('source', type=Path, help='OpenMVS folder containing dense.npz')
    parser.add_argument('images', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    src, photos, out = args.source, args.images.resolve(), args.output
    cameras = json.loads((src/'dense_cameras.json').read_text())
    with np.load(src/'dense.npz') as data:
        pts, colors = data['points'], data['colors']
    out.mkdir(parents=True,exist_ok=False)
    mvs = out/'openmvs'
    mvs.mkdir()
    def log(message):
        print(message, flush=True)
        with (out/'run.log').open('a',encoding='utf8') as f:
            print(message,file=f)
    buildings = detect_industrial_buildings(pts,log=log)
    if buildings is None:
        raise ValueError('No industrial hall in survey')
    settings = Settings(image_dir=photos,output_root=out)
    sfm = SimpleNamespace(up_vector=[0.,0.,1.],cameras=cameras,image_dir=photos,
                          sparse_dir=src.parent/'opensfm/sparse/0')
    dense = SimpleNamespace(points=pts,colors=colors,cameras=cameras,
                            point_count_raw=len(pts),point_count=len(pts))
    mesh = run_mesh(sfm,mvs,dense,out/'odm_texturing',settings,log=log,
                    prepared_buildings=buildings,detect_prepared_openings=True)
    if mesh is None:
        raise RuntimeError('Empty mesh')
    write_viewer_data(out,dense,mesh)
    meta = json.loads((out/'odm_texturing/mesh_meta.json').read_text())
    report = dict(mesh=meta,source=str(src),registered_photos=len(cameras))
    (out/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')


if __name__=='__main__':
    main()
