# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Select DROID episodes with both external cameras well calibrated, and download their raw files.

Selection uses the post-release calibration (cam2base_extrinsic_superset.json): successful
episodes whose two external cameras both have an IoU quality metric at or above --min-iou, one
episode per lab in turn and never two from the same DROID scene, drawn with a fixed seed. Downloads go over HTTPS from the public raw
bucket; each camera's stereo baseline comes from the Stereolabs factory calibration.

The benchmark's episodes are pinned in splits/droid_flow_bench_v1_episodes.json; --episode-list
downloads exactly those instead of selecting:

    python -m data_tools.droid_flow.select_download \
        --episode-list splits/droid_flow_bench_v1_episodes.json --name bench

Selecting them again from the calibration release (same result, slower):

    python -m data_tools.droid_flow.select_download --episodes 200 --min-iou 0.85 --max-per-lab 15 \
        --lab-cap RAIL=3 --name bench --exclude splits/droid_flow_dev_episodes.json
"""
import argparse
import json
import random
import re
import urllib.parse
import urllib.request
from pathlib import Path

from data_tools.droid_flow import DEFAULT_ROOT

BUCKET = 'https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1'
LISTING = ('https://storage.googleapis.com/storage/v1/b/gresearch/o?prefix=robotics/droid_raw/1.0.1/'
           '{rel}/recordings/MP4/')
STEREOLABS = 'https://calib.stereolabs.com/?SN={serial}'


def _https(url):
    """Reject anything but HTTPS, so a malformed URL can never read a local file."""

    if urllib.parse.urlsplit(url).scheme != 'https':
        raise ValueError(f'expected an https URL, got {url!r}')
    return url


def fetch(url, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size > 0:
        return
    tmp = path.with_suffix(path.suffix + '.part')
    urllib.request.urlretrieve(_https(url.replace(' ', '%20')), tmp)  # nosec B310
    tmp.rename(path)


def stereo_videos(rel):
    """Names of the stereo MP4s an episode has; some episodes only kept the mono exports."""
    listing = json.loads(urllib.request.urlopen(_https(LISTING.format(rel=rel).replace(' ', '%20')), timeout=60).read())  # nosec B310
    return {item['name'].split('/')[-1] for item in listing.get('items', []) if item['name'].endswith('-stereo.mp4')}


def baseline_m(serial):
    """Factory stereo baseline in metres from the Stereolabs calibration file."""
    text = urllib.request.urlopen(_https(STEREOLABS.format(serial=serial)), timeout=60).read().decode()  # nosec B310
    stereo = text[text.index('[STEREO]'):]
    return float(re.search(r'Baseline=([0-9.]+)', stereo).group(1)) / 1000.0


def candidates(calibration, min_iou):
    rows = []
    for episode, entry in calibration.items():
        cameras = [k for k in entry if k.isdigit()]
        if len(cameras) != 2 or '/success/' not in entry['relative_path']:
            continue
        if any(entry[f'{c}_metric_type'] != 'IoU' for c in cameras):
            continue
        quality = min(entry[f'{c}_quality_metric'] for c in cameras)
        if quality >= min_iou:
            rows.append((episode, entry, quality))
    return rows


def scene_id(episode, entry):
    """DROID's scene id from the episode metadata. Where it is unknown (-1, all of RAIL and most of IRIS),
    the same external cameras on the same day count as one scene: RAIL's unknown-scene episodes at
    IoU 0.85 all come from one day and one camera pair."""
    rel = entry['relative_path']
    url = f'{BUCKET}/{rel}/metadata_{episode}.json'.replace(' ', '%20')
    sid = json.loads(urllib.request.urlopen(_https(url), timeout=60).read()).get('scene_id', -1)  # nosec B310
    if sid not in (-1, None):
        return sid
    return rel.split('/')[0], tuple(sorted(k for k in entry if k.isdigit())), episode.split('+')[2][:10]


def select(rows, count, seed, intrinsics, max_per_lab=None, lab_caps=None):
    """Round-robin over labs; each episode needs stereo video for both cameras and a scene not yet used."""
    random.Random(seed).shuffle(rows)
    by_lab = {}
    for row in rows:
        by_lab.setdefault(row[1]['relative_path'].split('/')[0], []).append(row)
    chosen, scenes = [], set()

    def open_lab(lab):
        taken = sum(r[1]['relative_path'].split('/')[0] == lab for r in chosen)
        cap = (lab_caps or {}).get(lab, max_per_lab)
        return bool(by_lab[lab]) and (cap is None or taken < cap)

    while len(chosen) < count and any(open_lab(lab) for lab in by_lab):
        for lab in sorted(by_lab):
            while open_lab(lab):
                row = by_lab[lab].pop()
                serials = [k for k in row[1] if k.isdigit()]
                # Some episodes carry all-zero intrinsics in the calibration release.
                usable = all(intrinsics[row[0]][c]['cameraMatrix'][0] > 0 for c in serials)
                if not usable or not {f'{c}-stereo.mp4' for c in serials} <= stereo_videos(row[1]['relative_path']):
                    continue
                scene = scene_id(row[0], row[1])
                if scene not in scenes:
                    chosen.append(row)
                    scenes.add(scene)
                    break
            if len(chosen) == count:
                break
    return chosen


def download(out, episode, rel, serials):
    root = out / 'raw' / episode
    fetch(f'{BUCKET}/{rel}/metadata_{episode}.json', root / 'metadata.json')
    fetch(f'{BUCKET}/{rel}/trajectory.h5', root / 'trajectory.h5')
    for serial in serials:
        fetch(f'{BUCKET}/{rel}/recordings/MP4/{serial}-stereo.mp4', root / f'{serial}-stereo.mp4')
    return json.loads((root / 'metadata.json').read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--min-iou', type=float, default=0.85)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--out', type=Path, default=DEFAULT_ROOT)
    parser.add_argument('--name', default='pilot', help='writes <name>_episodes.json')
    parser.add_argument('--exclude', nargs='*', default=[], help='episode lists (paths) whose episodes are not picked again')
    parser.add_argument('--max-per-lab', type=int, help='cap so no lab dominates the set')
    parser.add_argument('--lab-cap', nargs='*', default=[], metavar='LAB=N',
                        help='per-lab caps overriding --max-per-lab (e.g. RAIL=3: all its episodes are one scene)')
    parser.add_argument('--episode-list', type=Path,
                        help='download the episodes of this list (e.g. the pinned benchmark split) instead of selecting')
    args = parser.parse_args()

    if args.episode_list is not None:
        manifest = json.loads(args.episode_list.read_text())
        for ep in manifest:
            download(args.out, ep['episode'], ep['relative_path'], sorted(ep['cameras']))
            print(f"{ep['episode']}: {ep['lab']}")
        (args.out / f'{args.name}_episodes.json').write_text(json.dumps(manifest, indent=1))
        return

    calibration_dir = args.out / 'calibration'
    calibration = json.loads((calibration_dir / 'cam2base_extrinsic_superset.json').read_text())
    intrinsics = json.loads((calibration_dir / 'intrinsics.json').read_text())
    taken = {e['episode'] for f in args.exclude for e in json.loads(Path(f).read_text())}
    rows = [r for r in candidates(calibration, args.min_iou) if r[0] in intrinsics and r[0] not in taken]
    lab_caps = {lab: int(n) for lab, n in (spec.split('=') for spec in args.lab_cap)}
    chosen = select(rows, args.episodes, args.seed, intrinsics, args.max_per_lab, lab_caps)

    manifest = []
    for episode, entry, quality in chosen:
        rel = entry['relative_path']
        metadata = download(args.out, episode, rel, sorted(k for k in entry if k.isdigit()))
        cameras = {}
        for serial in sorted(k for k in entry if k.isdigit()):
            fx, cx, fy, cy = intrinsics[episode][serial]['cameraMatrix']
            cameras[serial] = {
                'cam2base': entry[serial],
                'iou': entry[f'{serial}_quality_metric'],
                'intrinsics': [fx, fy, cx, cy],
                'size': [intrinsics[episode][serial]['width'], intrinsics[episode][serial]['height']],
                'baseline_m': baseline_m(serial),
            }
        manifest.append({
            'episode': episode, 'lab': rel.split('/')[0], 'relative_path': rel,
            'robot_serial': metadata.get('robot_serial'), 'task': metadata.get('current_task'),
            'trajectory_length': metadata.get('trajectory_length'), 'min_iou': quality,
            'cameras': cameras,
        })
        print(f'{episode}: {rel.split("/")[0]} iou>={quality:.3f} {metadata.get("current_task")!r}')
    (args.out / f'{args.name}_episodes.json').write_text(json.dumps(manifest, indent=1))


if __name__ == '__main__':
    main()
