# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NVIDIA-Source-Code-License-NC

"""Download the raw files of the benchmark's pinned DROID episodes.

The episodes (eval/splits/droid_flow_episodes.json) are successful episodes whose two external cameras
both have an IoU quality metric of at least 0.85 in DROID's post-release calibration, one per
scene, with their calibration and factory stereo baselines recorded. Downloads go over HTTPS from
the public raw bucket into $FOUNDATIONFLOW_DATA/droid_flow, which also gets bench_episodes.json.

    python -m data_tools.droid_flow.select_download
"""
import argparse
import json
import urllib.parse
import urllib.request
from pathlib import Path

from data_tools.droid_flow import DEFAULT_ROOT, EPISODES

BUCKET = 'https://storage.googleapis.com/gresearch/robotics/droid_raw/1.0.1'
EPISODE_LIST = Path(__file__).resolve().parents[2] / 'eval' / 'splits' / 'droid_flow_episodes.json'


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


def download(episode, rel, serials):
    root = DEFAULT_ROOT / 'raw' / episode
    fetch(f'{BUCKET}/{rel}/metadata_{episode}.json', root / 'metadata.json')
    fetch(f'{BUCKET}/{rel}/trajectory.h5', root / 'trajectory.h5')
    for serial in serials:
        fetch(f'{BUCKET}/{rel}/recordings/MP4/{serial}-stereo.mp4', root / f'{serial}-stereo.mp4')


def main():
    argparse.ArgumentParser(description=__doc__.split('\n\n')[0]).parse_args()
    manifest = json.loads(EPISODE_LIST.read_text())
    for ep in manifest:
        download(ep['episode'], ep['relative_path'], sorted(ep['cameras']))
        print(f"{ep['episode']}: {ep['lab']}", flush=True)
    EPISODES.write_text(json.dumps(manifest, indent=1))


if __name__ == '__main__':
    main()
