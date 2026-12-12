# -*- coding: utf-8 -*-
"""infer_json.py —— 官方 infer.py 的结构化导出包装（新增文件，不改官方代码）。

与 infer.py 完全同一条推理路径（同一配置文件、同一网络、同一角点分组），区别只有两点：
  1) 每个窗口除可视化外，把四角像素坐标与 score 写成 JSON；
  2) 单张图没有检出窗口时不让整批崩掉，记 0 个窗口继续。

坐标约定：与原图同一像素坐标系，角点顺序 左上、左下、右下、右上。
用法：
  python infer_json.py --cfg experiments/resnet/infer_resnet18.yaml \
      --model weights/resnet18.tar --infer /path/to/image/dir [--batch 4] [--json DIR]
"""
import argparse
import copy
import glob
import json
import os
import time

import torch
from torch.utils.data import DataLoader

import _init_paths  # noqa: F401  (adds project dirs to sys.path)

from common_pytorch.dataset.all_dataset import *  # noqa: F401,F403
from common_pytorch.config_pytorch import (update_config_from_file,
                                           update_config_from_args,
                                           s_args, s_config, s_config_file)
from common_pytorch.common_loss.balanced_parallel import DataParallelModel
from common_pytorch.group.tag_group import (HeatmapParser,
                                           group_corners_on_tags)
from common.utility.image_processing_cv import flip
from loss.heatmap import get_default_loss_config, get_merge_func
from core.loader import infer_facade_Dataset

from torch import nn

exec('from common_pytorch.blocks.' + s_config.pytorch.block +
     ' import get_default_network_config, get_pose_net, init_pose_net')


def _extra_args():
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument('--batch', type=int, default=0,
                    help='每张卡的 batch（覆盖 yaml 里的 batch_images_per_ctx）')
    ap.add_argument('--json', type=str, default='',
                    help='JSON 输出目录，默认 <infer>/infer_json')
    ap.add_argument('--min-score', type=float, default=0.0,
                    help='导出时过滤掉低于该 score 的窗口')
    ap.add_argument('--window-t', type=float, default=-1.0,
                    help='覆盖配置里的 test.windowT（默认 0.5）')
    ap.add_argument('--center-t', type=float, default=-1.0,
                    help='覆盖配置里的 test.centerT（默认 0.5）')
    known, _ = ap.parse_known_args()
    return known


def _load_ckpt(net, path):
    ckpt = torch.load(path, map_location='cpu')
    sd = ckpt['network'] if isinstance(ckpt, dict) and 'network' in ckpt else ckpt
    # 官方权重键带 module. 前缀（DataParallel 保存）；顺手兼容没有前缀的
    cur = net.state_dict()
    if any(k.startswith('module.') for k in sd) and not any(
            k.startswith('module.') for k in cur):
        sd = {k[len('module.'):]: v for k, v in sd.items()}
    elif any(k.startswith('module.') for k in cur) and not any(
            k.startswith('module.') for k in sd):
        sd = {'module.' + k: v for k, v in sd.items()}
    net.load_state_dict(sd)


def main():
    extra = _extra_args()

    config = copy.deepcopy(s_config)
    config.network = get_default_network_config()
    config.loss = get_default_loss_config()
    config = update_config_from_file(config, s_config_file, check_necessity=True)
    config = update_config_from_args(config, s_args)
    if extra.batch > 0:
        config.dataiter.batch_images_per_ctx = int(extra.batch)
    if extra.window_t >= 0:
        config.test.windowT = float(extra.window_t)
    if extra.center_t >= 0:
        config.test.centerT = float(extra.center_t)

    if not os.path.exists(s_args.infer):
        print('invalid infer path')
        raise SystemExit(-1)

    out_vis = os.path.join(s_args.infer, 'infer_result')
    os.makedirs(out_vis, exist_ok=True)
    out_json = extra.json or os.path.join(s_args.infer, 'infer_json')
    os.makedirs(out_json, exist_ok=True)

    os.environ['CUDA_VISIBLE_DEVICES'] = str(config.pytorch.gpus)
    devices = [int(i) for i in str(config.pytorch.gpus).split(',')]

    # 只认小写 *.jpg / *.png —— 与官方 infer.py 一致
    infer_imdbs = sorted(glob.glob(os.path.join(s_args.infer, '*.jpg')))
    infer_imdbs += sorted(glob.glob(os.path.join(s_args.infer, '*.png')))
    if not infer_imdbs:
        print('no lowercase *.jpg / *.png under %s' % s_args.infer)
        raise SystemExit(-1)

    merge_hm_flip_func, merge_tag_flip_func = get_merge_func(config.loss)
    dataset = infer_facade_Dataset(infer_imdbs, config.train.patch_width,
                                   config.train.patch_height, config.aug)
    batch_size = max(1, len(devices) * int(config.dataiter.batch_images_per_ctx))
    loader = DataLoader(dataset=dataset, batch_size=batch_size)

    assert os.path.exists(s_args.model), 'Cannot find model!'
    net = get_pose_net(config.network, config.loss.ae_feat_dim,
                       num_corners if not config.loss.useCenterNet
                       else num_corners + 1)
    net = DataParallelModel(net).cuda()
    _load_ckpt(net, s_args.model)
    net.eval()
    print('[infer_json] %d images, batch=%d, gpus=%s'
          % (len(infer_imdbs), batch_size, config.pytorch.gpus))

    t0 = time.time()
    heatmaps_list, tagmaps_list = [], []
    with torch.no_grad():
        for _data in loader:
            batch_data = _data.cuda()
            heatmaps, tagmaps = net(batch_data)
            batch_flip = flip(batch_data, dims=3)
            hm_f, tag_f = net(batch_flip)
            heatmaps = merge_hm_flip_func(heatmaps, hm_f, flip_pairs)
            tagmaps = merge_tag_flip_func(tagmaps, tag_f, flip_pairs)
            heatmaps_list.append(heatmaps)
            tagmaps_list.append(tagmaps)

    heatmaps = torch.cat(heatmaps_list)
    tagmaps = torch.cat(tagmaps_list)
    heatmaps = nn.UpsamplingBilinear2d(
        (config.train.patch_height, config.train.patch_width)).cuda()(heatmaps)
    tagmaps = nn.UpsamplingBilinear2d(
        (config.train.patch_height, config.train.patch_width)).cuda()(tagmaps)
    heatmaps = heatmaps.cpu().numpy().astype(float)
    tagmaps = tagmaps.cpu().numpy().astype(float)

    imdb_list = loader.dataset.db
    parser = HeatmapParser(config.loss, config.test.useCenter,
                           config.test.centerT, imdb_list)
    pw, ph = config.train.patch_width, config.train.patch_height

    windows_list = []
    for n_s in range(heatmaps.shape[0]):
        try:
            wins = group_corners_on_tags(
                n_s, parser, heatmaps[n_s], tagmaps[n_s], pw, ph,
                imdb_list[n_s]['im_width'], imdb_list[n_s]['im_height'],
                rectify=config.test.rectify, winScoreThres=config.test.windowT)
        except Exception as exc:  # 无角点/分组失败：按 0 窗处理
            print('[warn] %s: %s' % (
                os.path.basename(imdb_list[n_s]['image']), exc))
            wins = []
        windows_list.append(wins)

    # 可视化 + JSON
    facade.plot(windows_list, imdb_list, out_vis)

    index = {'images': [], 'count': len(imdb_list)}
    total = 0
    for s_idx, rec in enumerate(imdb_list):
        wins = []
        for w in windows_list[s_idx]:
            sc = float(w['score'])
            if sc < extra.min_score:
                continue
            pos = [[float(p[0]), float(p[1])] for p in w['position'][:, :2]]
            wins.append({'position': pos, 'score': sc})
        total += len(wins)
        name = os.path.basename(rec['image'])
        doc = {'image': name, 'width': int(rec['im_width']),
               'height': int(rec['im_height']), 'windows': wins,
               'corner_order': ['left_top', 'left_bottom',
                                'right_bottom', 'right_top']}
        with open(os.path.join(out_json, os.path.splitext(name)[0] + '.json'),
                  'w', encoding='utf-8') as fh:
            json.dump(doc, fh, ensure_ascii=False, indent=1)
        index['images'].append({'image': name, 'windows': len(wins)})

    with open(os.path.join(out_json, 'index.json'), 'w', encoding='utf-8') as fh:
        json.dump(index, fh, ensure_ascii=False, indent=1)
    print('[infer_json] %d images, %d windows, %.1fs -> %s'
          % (len(imdb_list), total, time.time() - t0, out_json))


if __name__ == '__main__':
    main()
