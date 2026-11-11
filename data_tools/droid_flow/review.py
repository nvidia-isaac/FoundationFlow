# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Review sheets for a DROID-Flow version, and the warp check recorded in its QC file.

Panels (2 x 3):
  frame 1 | frame 2 | stereo depth
  GT flow on all valid pixels (static background is white, the evaluated moving-robot region is
  outlined; rejected pixels grey) | warp error |I1 - I2(x + flow)| | 3D endpoint error vs stereo

The warp check is independent of depth and calibration: if the GT flow is right, frame 2 sampled
at x + flow reproduces frame 1 on robot pixels, so its error drops well below the error of assuming
no motion. Adds warp_err_gt, warp_err_zero, warp_ratio and sheet to every pair of
<version>_qc.json, so it is part of building a version.

    python -m data_tools.droid_flow.review --version bench_v1
"""
import argparse
import html
import json
from pathlib import Path

import cv2
import numpy as np

from data_tools.droid_flow import DEFAULT_ROOT

TILE_W = 640
WARP_MIN_FLOW_PX = 5.0


def gradient_weight(gray):
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx ** 2 + gy ** 2)


def flow_to_rgb(flow, scale):
    mag = np.linalg.norm(flow, axis=-1)
    hsv = np.zeros(flow.shape[:2] + (3,), np.uint8)
    hsv[..., 0] = ((np.arctan2(-flow[..., 1], -flow[..., 0]) + np.pi) / (2 * np.pi) * 180).astype(np.uint8)
    hsv[..., 1] = np.clip(mag / max(scale, 1e-6) * 255, 0, 255).astype(np.uint8)
    hsv[..., 2] = 255
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def colormap(x, lo, hi, cmap=cv2.COLORMAP_TURBO, mask=None):
    v = np.clip((x - lo) / max(hi - lo, 1e-9), 0, 1)
    out = cv2.applyColorMap((v * 255).astype(np.uint8), cmap)[..., ::-1].copy()
    if mask is not None:
        out[~mask] = 235
    return out


def diverging(x, scale, mask):
    v = np.clip(x / max(scale, 1e-9), -1, 1)
    out = np.full(x.shape + (3,), 255, np.float32)
    out[..., 0] -= np.clip(-v, 0, 1) * 200   # towards the camera: blue
    out[..., 1] -= np.abs(v) * 200
    out[..., 2] -= np.clip(v, 0, 1) * 200    # away: red
    out = out.astype(np.uint8)
    out[~mask] = 235
    return out


def label(img, text):
    img = cv2.resize(img, (TILE_W, round(img.shape[0] * TILE_W / img.shape[1])), interpolation=cv2.INTER_AREA)
    img = np.ascontiguousarray(img)
    cv2.rectangle(img, (0, 0), (TILE_W, 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def warp_error(d):
    """Warp check on valid robot pixels moving at least WARP_MIN_FLOW_PX.

    Returns the per-pixel error map of frame 2 sampled at x + GT flow, and the gradient-weighted
    mean errors with GT flow and with zero flow. Below a few pixels of motion both errors sit at
    the noise and specular floor of the smooth robot shells, so their ratio carries no information.
    """
    h, w = d['valid'].shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    f = d['flow']
    g1, g2 = (cv2.cvtColor(d[k], cv2.COLOR_RGB2GRAY).astype(np.float32) for k in ('image1', 'image2'))
    warped = cv2.remap(g2, u + f[..., 0], v + f[..., 1], cv2.INTER_LINEAR)
    m = d['valid'] & (d['region'] == 1) & (np.linalg.norm(f, axis=-1) >= WARP_MIN_FLOW_PX)
    err_gt = np.abs(warped - g1)
    if m.sum() < 100:
        return err_gt, None, None
    wt = gradient_weight(g1)[m]
    return err_gt, float((wt * err_gt[m]).sum() / wt.sum()), float((wt * np.abs(g2[m] - g1[m])).sum() / wt.sum())


def endpoint_3d_error(d, K):
    """3D distance (m) between each GT frame-2 point and the stereo point on the same pixel ray.

    Robot pixels: the transported mesh point at x + flow vs frame-2 stereo depth there. Background:
    the static point vs frame-2 stereo depth at the same pixel.
    """
    fx, fy, cx, cy = K
    h, w = d['valid'].shape
    v, u = np.mgrid[0:h, 0:w].astype(np.float32)
    mu, mv = u + d['flow'][..., 0], v + d['flow'][..., 1]
    z2_gt = np.where(d['region'] == 1, d['render_depth1'] + d['dz'], d['depth1'])
    z2_stereo = cv2.remap(d['depth2'], mu, mv, cv2.INTER_NEAREST)
    ray = np.sqrt(((mu - cx) / fx) ** 2 + ((mv - cy) / fy) ** 2 + 1)
    return np.abs(z2_stereo - z2_gt) * ray


def sheet(d, qc):
    valid, robot = d['valid'], d['region'] == 1
    moving = valid & robot & (np.linalg.norm(d['flow'], axis=-1) >= 2.0)
    z1 = d['depth1']
    zmax = np.percentile(z1[z1 > 0], 98) if (z1 > 0).any() else 2.0
    flow_scale = max(np.percentile(np.linalg.norm(d['flow'][moving], axis=-1), 98), 1.0) if moving.any() else 1.0
    fl = flow_to_rgb(d['flow'], flow_scale)
    fl[~valid] = (200, 200, 200)
    outline = cv2.morphologyEx(moving.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)).astype(bool)
    fl[outline] = (20, 20, 20)
    err_gt, med_gt, med_zero = warp_error(d)
    err3d = endpoint_3d_error(d, d['intrinsics'])
    ratio = f'{med_gt / med_zero:.2f}' if med_gt is not None and med_zero else '-'
    mm = np.median(err3d[moving]) * 1000 if moving.any() else float('nan')
    rows = [
        [label(d['image1'], f"frame 1 (t={qc['frame']})"), label(d['image2'], f"frame 2 (t={qc['frame'] + qc['gap']})"),
         label(colormap(z1, 0, zmax, mask=z1 > 0), f'stereo depth, 0-{zmax:.1f} m')],
        [label(fl, f'GT flow: static bg + robot, eval region outlined (max {flow_scale:.0f} px)'),
         label(colormap(err_gt, 0, 40, mask=valid), f'warp error |I1 - I2(x+flow)|, 0-40 (robot ratio {ratio})'),
         label(colormap(err3d * 1000, 0, 30, mask=valid), f'3D endpoint error vs stereo, 0-30 mm (robot median {mm:.1f})')],
    ]
    return np.concatenate([np.concatenate(r, 1) for r in rows], 0), med_gt, med_zero


def write_index(review, qcs):
    rows = []
    for x in qcs:
        flag = '' if x['qc_pass'] else ' style="background:#fdd"'
        ratio = '-' if x['warp_ratio'] is None else f"{x['warp_ratio']:.2f}"
        rows.append(f"<tr{flag}><td>{html.escape(x['lab'])}</td><td>{x['camera']}</td><td>{x['frame']}</td>"
                    f"<td>{x['gap']}</td><td>{html.escape(x['task'] or '')}</td><td>{x['valid_robot_moving']}</td>"
                    f"<td>{x['robot_depth_residual_median_m'] * 1000:.1f}</td><td>{x['robot_depth_within_tol']:.2f}</td>"
                    f"<td>{ratio}</td><td>{'yes' if x['qc_pass'] else 'NO'}</td>"
                    f"<td><a href='{Path(x['sheet']).name}'><img src='{Path(x['sheet']).name}' width=360></a></td></tr>")
    page = (f"<html><head><meta charset=utf-8><title>DROID-Flow review</title><style>body{{font-family:sans-serif;"
            f"font-size:13px}}td,th{{border-bottom:1px solid #ccc;padding:4px;vertical-align:top}}</style></head><body>"
            f"<h2>DROID-Flow: {len(qcs)} pairs</h2><p>moving = valid robot pixels moving &gt;2 px; resid = median "
            f"|stereo - rendered| robot depth; in tol = fraction within max(2 cm, 2%); warp ratio = gradient-weighted "
            f"error of frame 2 warped by GT flow over zero flow, on robot pixels moving &ge;{WARP_MIN_FLOW_PX:.0f} px "
            f"(lower is better). Red rows fail camera QC.</p><table><tr><th>lab</th><th>camera</th><th>t</th>"
            f"<th>gap</th><th>task</th><th>moving</th><th>resid mm</th><th>in tol</th><th>warp ratio</th><th>QC</th>"
            f"<th>sheet</th></tr>{''.join(rows)}</table></body></html>")
    (review / 'index.html').write_text(page)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--out', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--version', required=True, help='which <version>_qc.json to review')
    args = parser.parse_args()
    qcs = json.loads((args.out / f'{args.version}_qc.json').read_text())
    review = args.out / f'{args.version}_review'
    review.mkdir(exist_ok=True)
    for qc in qcs:
        d = dict(np.load(args.out / qc['file']))
        img, med_gt, med_zero = sheet(d, qc)
        qc['warp_err_gt'], qc['warp_err_zero'] = med_gt, med_zero
        qc['warp_ratio'] = med_gt / med_zero if med_gt is not None and med_zero else None
        name = f"{qc['episode']}_{qc['camera']}_{qc['frame']:05d}_g{qc['gap']}.jpg"
        cv2.imwrite(str(review / name), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
        qc['sheet'] = f'{args.version}_review/{name}'
    (args.out / f'{args.version}_qc.json').write_text(json.dumps(qcs, indent=1))
    write_index(review, qcs)
    print(f"{'episode':26} {'camera':9} {'t':>4} {'g':>2} {'robot':>7} {'valid':>7} {'moving':>7} {'res mm':>6} {'in tol':>6} {'warp GT':>7} {'zero':>5} {'ratio':>5} pass")
    for q in qcs:
        print(f"{q['episode'][:26]:26} {q['camera']:9} {q['frame']:4d} {q['gap']:2d} {q['robot_pixels']:7d} {q['valid_robot']:7d} {q['valid_robot_moving']:7d} "
              f"{q['robot_depth_residual_median_m'] * 1000:6.1f} {q['robot_depth_within_tol']:6.2f} "
              f"{q['warp_err_gt'] or -1:7.1f} {q['warp_err_zero'] or -1:5.1f} {q['warp_ratio'] or -1:5.2f} {'yes' if q['qc_pass'] else 'NO'}")


if __name__ == '__main__':
    main()
