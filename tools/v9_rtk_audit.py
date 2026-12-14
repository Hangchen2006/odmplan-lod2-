"""Read-only replay of the fixed-RTK gate on archived GUI results."""
import argparse
import json
from pathlib import Path

from recon import dji, sfm


def evaluate(run):
    rows = json.loads((run/'capture_metadata.json').read_text(encoding='utf8'))
    fixed = [m for m in rows if str(m.get('rtk_flag')) == '50']
    if len(fixed) < max(10, .8*len(rows)):
        return dict(state='skipped',fixed=len(fixed))
    model = sfm._import_pycolmap().Reconstruction(str(run/'opensfm/sparse/0'))
    fit = dji.align_reconstruction_to_gps(
        model,fixed,apply_transform=False,include_errors=True)
    review = sfm._rtk_review(fit.get('errors_m',{}),len(fixed),model.num_reg_images())
    return dict(state='retry' if review['reasons'] else 'pass',fixed=len(fixed),**review)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    parser.add_argument('output',type=Path)
    args = parser.parse_args()
    data = {}
    for path in sorted(args.root.glob('*/*/capture_metadata.json')):
        key = str(path.parent.relative_to(args.root))
        row = data[key] = evaluate(path.parent)
        print(key,row['state'],row.get('inliers'),row.get('camera_rmse'),row.get('reasons'))
    if not data:
        raise ValueError('No archived GUI trials')
    with args.output.open('x',encoding='utf8') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)


if __name__ == '__main__':
    main()
