# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Segment the wrist-camera assembly in every frame of a pair set with SAM2.1 (hiera-large).

Prompts come from the robot model at that frame: a positive point at the visible part of the wrist
camera box, negative points on the rendered gripper base, fingers and wrist link. Of SAM2's three
candidate masks, the kept one contains the positive point, overlaps the rendered gripper and arm
least, and scores highest. Writes <out>/<version>_wrist_masks.npz (key '<episode>/<camera>/<frame>')
and a contact sheet for review. SAM2 is an external checkout (facebookresearch/sam2, commit 2b90b9f)
with checkpoints/sam2.1_hiera_large.pt downloaded.

    python -m data_tools.droid_flow.segment_wrist --sam2 <sam2 checkout> \
        --episodes bench_episodes.json --version bench_pairs
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import cv2
import h5py
import numpy as np
import torch

from data_tools.droid_flow import DEFAULT_ROOT
from data_tools.droid_flow.build import DEFAULT_OFFSET_MS, GRIPPER_YAW, Renderer, cam_to_base, wrist_offset
from data_tools.droid_flow.robot import Robot
from data_tools.droid_flow.timing import Timeline

SAM2_CKPT = 'checkpoints/sam2.1_hiera_large.pt'
SAM2_CONFIG = 'configs/sam2.1/sam2.1_hiera_l.yaml'


def part_map(robot, render, base2cam, timeline, frame, height):
    verts, faces = robot.pose(*timeline.state(timeline.time(frame, height / 2)))
    pts = verts @ base2cam[:3, :3].T + base2cam[:3, 3]
    tri, _ = render.cast(pts, faces, (0, height))
    parts = robot.face_parts()
    return np.where(tri >= 0, parts[np.maximum(tri, 0)], '')


def interior_points(mask, count, rng):
    m = cv2.erode(mask.astype(np.uint8), np.ones((7, 7), np.uint8)).astype(bool)
    ys, xs = np.nonzero(m if m.sum() >= count else mask)
    if len(xs) == 0:
        return np.zeros((0, 2))
    pick = rng.choice(len(xs), size=min(count, len(xs)), replace=False)
    return np.stack([xs[pick], ys[pick]], -1).astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--version', required=True, help='pair set to segment (<version>_qc.json)')
    parser.add_argument('--episodes', default='bench_episodes.json')
    parser.add_argument('--sam2', type=Path, required=True, help='facebookresearch/sam2 checkout with checkpoints')
    parser.add_argument('--robot-dir', type=Path, help='Menagerie models (default: <out>/robot)')
    args = parser.parse_args()
    sys.path.insert(0, str(args.sam2.resolve()))
    from sam2.build_sam import build_sam2
    from sam2.sam2_image_predictor import SAM2ImagePredictor
    predictor = SAM2ImagePredictor(build_sam2(SAM2_CONFIG, str(args.sam2 / SAM2_CKPT), device='cuda'))

    eps = {e['episode']: e for e in json.loads((args.out / args.episodes).read_text())}
    qcs = json.loads((args.out / f'{args.version}_qc.json').read_text())
    masks, tiles = {}, []
    for q in qcs:
        cam = eps[q['episode']]['cameras'][q['camera']]
        traj = h5py.File(args.out / 'raw' / q['episode'] / 'trajectory.h5')
        robot = Robot(gripper_yaw=GRIPPER_YAW, wrist_camera=wrist_offset(traj),
                      robot_dir=args.robot_dir or args.out / 'robot')
        timeline = Timeline(traj, q['camera'], DEFAULT_OFFSET_MS, 0.0, cam['size'][1])
        render = Renderer(cam['intrinsics'], cam['size'])
        base2cam = np.linalg.inv(cam_to_base(cam['cam2base']))
        d = np.load(args.out / q['file'])
        for frame, image in ((q['frame'], d['image1']), (q['frame'] + q['gap'], d['image2'])):
            key = f"{q['episode']}/{q['camera']}/{frame}"
            if key in masks:
                continue
            # Prompts depend only on the frame, not on which frames were segmented before it.
            rng = np.random.default_rng(zlib.crc32(key.encode()))
            parts = part_map(robot, render, base2cam, timeline, frame, cam['size'][1])
            box = parts == 'wrist_camera'
            if box.sum() < 30:
                continue
            pos = interior_points(box, 3, rng)
            neg = np.concatenate([interior_points(parts == p, 3, rng) for p in ('gripper', 'fingers', 'arm')])
            with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
                predictor.set_image(image)
                cand, score, _ = predictor.predict(point_coords=np.concatenate([pos, neg]),
                                                   point_labels=np.r_[np.ones(len(pos)), np.zeros(len(neg))],
                                                   multimask_output=True)
            robot_other = np.isin(parts, ['gripper', 'fingers', 'arm'])
            best, best_key = None, None
            for m, s in zip(cand.astype(bool), score):
                inside = m[pos[:, 1].astype(int), pos[:, 0].astype(int)].mean()
                overlap = (m & robot_other).sum() / max(m.sum(), 1)
                rank = (inside >= 0.5, -overlap, float(s))
                if best_key is None or rank > best_key:
                    best, best_key = m, rank
            masks[key] = best
            if len(tiles) < 40 and frame == q['frame']:
                ys, xs = np.nonzero(box | best)
                cy, cx = int(ys.mean()), int(xs.mean())
                r = 110
                vis = image.copy()
                vis[best] = (0.45 * vis[best] + 0.55 * np.array([255, 0, 200])).astype(np.uint8)
                edge = cv2.morphologyEx(box.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
                vis[edge] = (0, 255, 255)
                crop = vis[max(0, cy - r):cy + r, max(0, cx - r):cx + r]
                crop = cv2.copyMakeBorder(crop, 0, 2 * r - crop.shape[0], 0, 2 * r - crop.shape[1], cv2.BORDER_CONSTANT)
                crop = cv2.resize(crop, (300, 300), interpolation=cv2.INTER_NEAREST)
                cv2.putText(crop, f"{q['lab']} {q['camera']} t{frame}", (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
                tiles.append(crop)
            print(key, 'mask px', int(best.sum()), 'box px', int(box.sum()), flush=True)
    np.savez_compressed(args.out / f'{args.version}_wrist_masks.npz', **{k: v for k, v in masks.items()})
    while len(tiles) % 5:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.concatenate([np.concatenate(tiles[i:i + 5], 1) for i in range(0, len(tiles), 5)], 0)
    cv2.imwrite(str(args.out / f'{args.version}_wrist_masks.jpg'), sheet[..., ::-1])


if __name__ == '__main__':
    main()
