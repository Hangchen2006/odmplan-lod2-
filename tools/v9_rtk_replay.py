"""Fault injection in a standalone worker. Never imported by the GUI."""
import argparse
import json
from pathlib import Path

from recon import job_runner, sfm


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trial',type=Path,help='Archived trial with settings.json and status.json')
    parser.add_argument('output',type=Path,help='New directory')
    parser.add_argument('--reject-all',action='store_true',help='Supply the same model for every attempt')
    args = parser.parse_args()
    source = args.trial.resolve()
    root = args.output.resolve()
    cfg = json.loads((source/'settings.json').read_text(encoding='utf8'))
    run = json.loads((source/'status.json').read_text(encoding='utf8'))['run']
    sparse = source/run/'opensfm/sparse/0'
    if not (sparse/'images.bin').is_file():
        raise FileNotFoundError(sparse)
    root.mkdir(parents=True,exist_ok=False)
    cfg.update(output_root=str(root),reuse_mvs=False)
    job = root/'settings.json'
    job.write_text(json.dumps(cfg,ensure_ascii=False,indent=2),encoding='utf8')
    py = sfm._import_pycolmap()
    original = py.incremental_mapping

    def inject(db, images, out, options):
        if not args.reject_all:
            py.incremental_mapping = original
        model = py.Reconstruction(str(sparse))
        with (root/'injection.jsonl').open('a',encoding='utf8') as stream:
            stream.write(json.dumps(dict(source=str(sparse),tag=Path(out).name,
                                         registered=model.num_reg_images()),ensure_ascii=False)+'\n')
        return {0:model}

    py.incremental_mapping = inject
    try:
        job_runner.EVENT_PATH = root/'events.jsonl'
        return job_runner.main(str(job))
    finally:
        py.incremental_mapping = original
        job_runner.EVENT_PATH = None


if __name__=='__main__':
    raise SystemExit(main())
