// Viewers: the input with FoundationFlow's optical flow, its 3D scene flow as an interactive point cloud
// that plays in step with the video, and (benchmarks) every method's optical flow and depth change.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { LineSegments2 } from 'three/addons/lines/LineSegments2.js';
import { LineSegmentsGeometry } from 'three/addons/lines/LineSegmentsGeometry.js';
import { LineMaterial } from 'three/addons/lines/LineMaterial.js';

const BENCHMARKS = {
  kitti: { title: 'KITTI', domain: 'Driving, real', depth: 'FoundationStereo depth', metric: 'SF outliers (%)',
    scores: ['5.51', '25.15', '14.59', '62.31'] },
  spring: { title: 'Spring', domain: 'Animation', depth: 'FoundationStereo depth', metric: 'SF outliers (%)',
    scores: ['13.71', '19.13', '14.52', '56.96&dagger;'] },
  adt: { title: 'ADT-Flow', domain: 'Egocentric, real', depth: 'digital-twin depth', metric: 'EPE3D (mm)',
    scores: ['5.77', '31.54', '10.52', '72.15'] },
  dr: { title: 'Dynamic Replica', domain: 'Indoor characters', depth: 'rendered depth', metric: 'EPE3D (mm)',
    scores: ['1.48', '3.44', '4.26', '21.71&dagger;'] },
  pstudio: { title: 'Panoptic Studio', domain: 'Human motion, real', depth: 'MegaSaM depth', metric: 'EPE3D (mm)',
    scores: ['24.36', '40.68', '25.21', '37.21'] },
  droid: { title: 'DROID-Flow', domain: 'Robot manipulation, real', depth: 'FoundationStereo depth', metric: 'EPE3D (mm)',
    scores: ['3.26', '7.22', '5.85', '10.79'] },
};
const NAMES = ['Ours', 'WAFT', 'MS-RAFT-3D (Things)', 'ZeroMSF'];

const DAVIS = '<a href="https://davischallenge.org/" target="_blank" rel="noopener">DAVIS</a>';
const DEXYCB = '<a href="https://dex-ycb.github.io/" target="_blank" rel="noopener">DexYCB</a>';
const WILD = {
  breakdance: { title: 'Breakdance', source: `${DAVIS} monocular video`, depth: 'Depth Anything 3 depth from the single video' },
  roundabout: { title: 'Roundabout', source: `${DAVIS} monocular video, panning camera`, depth: 'Depth Anything 3 depth from the single video' },
  drift: { title: 'Drift car', source: `${DAVIS} monocular video, fast panning camera`, depth: 'Depth Anything 3 depth from the single video' },
  soapbox: { title: 'Soapbox', source: `${DAVIS} monocular video`, depth: 'Depth Anything 3 depth from the single video' },
  horsejump: { title: 'Horse jump', source: `${DAVIS} monocular video, panning camera`, depth: 'Depth Anything 3 depth from the single video' },
  dexycb: { title: 'Hand and object', source: `${DEXYCB} hand-object grasping`, depth: 'RealSense depth sensor' },
};

const TAIL = 20;  // frames of history drawn behind each track

// Camera coordinates (x right, y down, z forward) to three.js (x right, y up, z backward).
const flip = new THREE.Matrix4().makeScale(1, -1, -1);

// Point cloud, motion arrows, moving mask, camera poses and 3D tracks for one clip, from
// assets/cloud/CLIP.json + .bin (see tools/clips.py). Points take their colours from the input video,
// which shows the frame in its top (or left) half.
class CloudPlayer {
  constructor(host, video) {
    this.host = host;
    this.video = video;
    this.cache = new Map();
    this.mode = 'flow';
    THREE.ColorManagement.enabled = false;  // colours are stored as displayed
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.outputColorSpace = THREE.LinearSRGBColorSpace;
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(0xffffff);
    host.prepend(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.overlay = new THREE.Scene();  // arrows and lines, drawn over the points: most start on a surface
    this.renderer.autoClear = false;
    this.camera = new THREE.PerspectiveCamera(50, 1, 0.01, 1000);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.renderer.domElement.addEventListener('dblclick', () => this.resetView());
    // Touch browsers do not send dblclick from a canvas that handles its own gestures: detect a double tap.
    let lastTap = null;
    this.renderer.domElement.addEventListener('pointerup', (e) => {
      if (e.pointerType !== 'touch') return;
      const near = lastTap && e.timeStamp - lastTap.t < 300 && Math.hypot(e.clientX - lastTap.x, e.clientY - lastTap.y) < 30;
      if (near) this.resetView();
      lastTap = near ? null : { t: e.timeStamp, x: e.clientX, y: e.clientY };
    });
    this.material = new THREE.ShaderMaterial({
      uniforms: { map: { value: null }, size: { value: 1 }, scale: { value: 1 }, highlight: { value: 0 } },
      vertexShader: `
        uniform float size, scale;
        attribute vec2 st;
        attribute float mov;
        varying vec2 vSt;
        varying float vMov;
        void main() {
          vSt = st;
          vMov = mov;
          vec4 mv = modelViewMatrix * vec4(position, 1.0);
          gl_PointSize = size * scale / -mv.z;
          gl_Position = projectionMatrix * mv;
        }`,
      // Faded, so the arrows read; with highlight, moving points in orange and the static scene in gray.
      fragmentShader: `
        uniform sampler2D map;
        uniform float highlight;
        varying vec2 vSt;
        varying float vMov;
        void main() {
          vec3 c = texture2D(map, vSt).rgb;
          vec3 faded = 0.85 * c + 0.15 * 235.0 / 255.0;
          vec3 gray = mix(vec3(dot(c, vec3(0.299, 0.587, 0.114))), vec3(0.93), 0.55);
          vec3 lit = mix(c, vec3(0.96, 0.45, 0.08), 0.5);
          gl_FragColor = vec4(highlight > 0.5 ? (vMov > 0.5 ? lit : gray) : faded, 1.0);
        }`,
    });
    this.lineMaterials = [];
    new ResizeObserver(() => this.resize()).observe(host);
    this.frame = -1;
  }

  lineMaterial(width) {
    const m = new LineMaterial({ linewidth: width, vertexColors: true });
    m.resolution.copy(this.renderer.getSize(new THREE.Vector2()));
    this.lineMaterials.push(m);
    return m;
  }

  resize() {
    const w = this.host.clientWidth, h = this.host.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.material.uniforms.scale.value = this.renderer.getDrawingBufferSize(new THREE.Vector2()).y / 2;
    for (const m of this.lineMaterials) m.resolution.set(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  // The .bin is one deflate stream: arrows and track positions (float32), then bytes: depth high and
  // low (row deltas), the moving mask, arrow colours, track colours.
  async fetchClip(name) {
    if (this.cache.has(name)) return this.cache.get(name);
    const [meta, buf] = await Promise.all([
      fetch(`assets/cloud/${name}.json`).then((r) => r.json()),
      fetch(`assets/cloud/${name}.bin`).then((r) => new Response(r.body.pipeThrough(new DecompressionStream('deflate'))).arrayBuffer()),
    ]);
    const [gw, gh] = meta.grid, n = gw * gh, T = meta.frames, N = meta.tracks;
    const A = meta.arrows.reduce((a, b) => a + b, 0);
    const bytes = new Uint8Array(buf, 4 * (6 * A + 3 * N * T));
    const depth = new Uint16Array(T * n);
    for (let r = 0; r < T * gh; r++) {
      let q = 0;
      for (let j = r * gw; j < (r + 1) * gw; j++) {
        q = (q + (bytes[j] << 8 | bytes[T * n + j])) & 0xffff;
        depth[j] = q;
      }
    }
    const clip = {
      meta, depth,
      segs: new Float32Array(buf, 0, A * 6),
      tracks: new Float32Array(buf, 24 * A, 3 * N * T),
      moving: bytes.subarray(2 * T * n, 3 * T * n),
      acol: bytes.subarray(3 * T * n, 3 * T * n + 3 * A),
      tcol: bytes.subarray(3 * T * n + 3 * A, 3 * T * n + 3 * A + 3 * N),
      // Camera-to-world poses as three.js matrices, in three.js coordinates.
      poses: meta.poses.map((p) => flip.clone().multiply(new THREE.Matrix4().set(...p, 0, 0, 0, 1)).multiply(flip)),
    };
    this.cache.set(name, clip);
    return clip;
  }

  async load(name) {
    const clip = await this.fetchClip(name);
    Object.assign(this, clip);
    const { meta } = clip;
    this.start = [0];
    for (const m of meta.arrows) this.start.push(this.start.at(-1) + m);
    // Log-quantised depth: 1..4095 spans far / range to far.
    this.lut = Float32Array.from({ length: 4096 }, (_, q) => (q ? meta.far * meta.range ** ((q - 1) / 4094 - 1) : 0));

    for (const obj of [this.points, this.shafts, this.heads, this.trails, this.path, this.frustum]) {
      if (obj) { obj.removeFromParent(); obj.geometry.dispose(); }
    }
    for (const obj of [this.shafts, this.heads]) obj?.material.dispose();
    const [gw, gh] = meta.grid, n = gw * gh;
    const [fx] = meta.K;
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3));
    geo.setAttribute('st', new THREE.BufferAttribute(new Float32Array(n * 2), 2));
    geo.setAttribute('mov', new THREE.BufferAttribute(new Float32Array(n), 1));
    const fov = Math.min(70, 2.2 * Math.atan(meta.size[1] / 2 / meta.K[1]) * 180 / Math.PI);
    // A new texture per clip: the GPU storage is sized to the first frame it sees.
    this.material.uniforms.map.value?.dispose();
    this.material.uniforms.map.value = new THREE.VideoTexture(this.video);
    // Cover a grid cell at the subject's depth; gl_PointSize is in pixels, scale is half the canvas height.
    this.material.uniforms.size.value = 1.6 * meta.stride * meta.pivot / fx / Math.tan(fov * Math.PI / 360);
    this.points = new THREE.Points(geo, this.material);
    this.points.matrixAutoUpdate = false;
    const most = Math.max(1, ...meta.arrows);
    const r = meta.radius;
    const shaft = new THREE.CylinderGeometry(r, r, 1, 6).translate(0, 0.5, 0);
    const head = new THREE.ConeGeometry(2.4 * r, 1, 10).translate(0, 0.5, 0);
    this.shafts = new THREE.InstancedMesh(shaft, new THREE.MeshBasicMaterial(), most);
    this.heads = new THREE.InstancedMesh(head, new THREE.MeshBasicMaterial(), most);
    // One buffer sized for every track's full tail, refilled each frame: three.js keeps the instance count of
    // the first upload, so growing or replacing the geometry draws only part of it.
    const trailGeo = new LineSegmentsGeometry();
    const cap = Math.max(1, meta.tracks * TAIL);
    trailGeo.setPositions(new Float32Array(6 * cap));
    trailGeo.setColors(new Float32Array(6 * cap));
    this.trails = new LineSegments2(trailGeo, this.trailMaterial ??= this.lineMaterial(2.5));
    this.path = new LineSegments2(this.pathGeometry(), this.pathMaterial ??= this.lineMaterial(3));
    this.frustum = new LineSegments2(this.frustumGeometry(), this.pathMaterial);
    this.frustum.matrixAutoUpdate = false;
    // Their bounds change every frame, so never cull them on stale ones.
    for (const obj of [this.points, this.shafts, this.heads, this.trails, this.path, this.frustum]) obj.frustumCulled = false;
    this.scene.add(this.points);
    this.overlay.add(this.shafts, this.heads, this.trails, this.path, this.frustum);
    this.camera.fov = fov;
    this.camera.near = meta.pivot * 0.02;
    this.camera.far = meta.far * 20;
    this.resize();
    this.resetView();
    this.frame = 0;
    this.setMode(this.mode);
  }

  // The camera's path: its centre in every frame, dark gray, in world (first-camera) coordinates.
  pathGeometry() {
    const pos = [], col = [];
    const c = new THREE.Vector3(), d = new THREE.Vector3();
    for (let t = 1; t < this.poses.length; t++) {
      c.setFromMatrixPosition(this.poses[t - 1]);
      d.setFromMatrixPosition(this.poses[t]);
      pos.push(c.x, c.y, c.z, d.x, d.y, d.z);
      col.push(0.25, 0.25, 0.25, 0.25, 0.25, 0.25);
    }
    const g = new LineSegmentsGeometry();
    if (pos.length) { g.setPositions(pos); g.setColors(col); }
    return g;
  }

  // A camera pyramid in camera coordinates, placed at the current pose every frame.
  frustumGeometry() {
    const { K: [fx, fy, cx, cy], size: [w, h], pivot } = this.meta;
    const s = 0.12 * pivot;
    const corners = [[0, 0], [w, 0], [w, h], [0, h]].map(([u, v]) => new THREE.Vector3((u - cx) / fx * s, -(v - cy) / fy * s, -s));
    const pos = [];
    for (let i = 0; i < 4; i++) {
      const a = corners[i], b = corners[(i + 1) % 4];
      pos.push(0, 0, 0, a.x, a.y, a.z, a.x, a.y, a.z, b.x, b.y, b.z);
    }
    const g = new LineSegmentsGeometry();
    g.setPositions(pos);
    g.setColors(pos.map(() => 0.1));
    return g;
  }

  // flow: arrows; moving: moving points highlighted; camera: world frame with the camera's path;
  // tracks: world frame with 3D tracks. The world frame is the first camera's.
  setMode(mode) {
    this.mode = mode;
    this.world = mode === 'camera' || mode === 'tracks';
    this.material.uniforms.highlight.value = mode === 'moving' ? 1 : 0;
    this.shafts.visible = this.heads.visible = mode === 'flow';
    this.trails.visible = mode === 'tracks';
    this.path.visible = this.frustum.visible = mode === 'camera';
    const t = this.frame;
    this.frame = -1;
    this.show(Math.max(0, t));
  }

  resetView() {
    if (!this.meta) return;
    const { center: [x, y, z], yaw, pitch } = this.meta;
    const a = yaw * Math.PI / 180, p = pitch * Math.PI / 180, d = 1.5 * z;
    this.controls.target.set(x, -y, -z);
    this.camera.position.set(x + d * Math.sin(a) * Math.cos(p), -y + d * Math.sin(p), -z + d * Math.cos(a) * Math.cos(p));
    this.camera.updateProjectionMatrix();
    this.controls.update();
  }

  // Frame t: unproject the depth grid (camera x right, y down, z forward -> three.js x, -y, -z).
  show(t) {
    if (!this.meta || t === this.frame) return;
    this.frame = t;
    const { grid: [gw, gh], stride, offset, K: [fx, fy, cx, cy], size: [w, h], layout: { wide } } = this.meta;
    const n = gw * gh, base = t * n;
    const pos = this.points.geometry.attributes.position.array;
    const st = this.points.geometry.attributes.st.array;
    const mov = this.points.geometry.attributes.mov.array;
    // Where the frame sits in the input video (texture v runs bottom to top).
    const su = wide ? 0.5 / w : 1 / w, sv = wide ? 1 / h : 0.5 / h;
    let k = 0;
    for (let i = 0; i < gh; i++) {
      const v = offset + i * stride;
      for (let j = 0; j < gw; j++) {
        const q = this.depth[base + i * gw + j];
        if (!q) continue;
        const z = this.lut[q], u = offset + j * stride;
        pos[3 * k] = (u - cx) / fx * z; pos[3 * k + 1] = -(v - cy) / fy * z; pos[3 * k + 2] = -z;
        st[2 * k] = (u + 0.5) * su; st[2 * k + 1] = 1 - (v + 0.5) * sv;
        mov[k] = this.moving[base + i * gw + j];
        k++;
      }
    }
    const g = this.points.geometry;
    g.setDrawRange(0, k);
    for (const key of ['position', 'st', 'mov']) g.attributes[key].needsUpdate = true;
    this.points.matrix.copy(this.world ? this.poses[t] : new THREE.Matrix4());
    this.frustum.matrix.copy(this.poses[t]);
    this.points.matrixWorldNeedsUpdate = this.frustum.matrixWorldNeedsUpdate = true;

    if (this.mode === 'flow') this.showArrows(t);
    if (this.mode === 'tracks') this.showTracks(t);
  }

  showArrows(t) {
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
    const a = new THREE.Vector3(), b = new THREE.Vector3(), dir = new THREE.Vector3(), c = new THREE.Color();
    const r = this.meta.radius;
    let count = 0;
    for (let i = this.start[t]; i < this.start[t + 1]; i++) {
      const s = this.segs.subarray(6 * i, 6 * i + 6);
      a.set(s[0], -s[1], -s[2]); b.set(s[3], -s[4], -s[5]);
      dir.subVectors(b, a);
      const len = dir.length();
      if (len < 1e-6) continue;
      dir.divideScalar(len);
      q.setFromUnitVectors(up, dir);
      const hl = Math.min(0.4 * len, 7 * r);
      m.compose(a, q, new THREE.Vector3(1, len - hl, 1));
      this.shafts.setMatrixAt(count, m);
      const w = Math.min(1, hl / (5 * r));  // narrower heads on short arrows, so dense slow motion stays legible
      m.compose(a.clone().addScaledVector(dir, len - hl), q, new THREE.Vector3(w, hl, w));
      this.heads.setMatrixAt(count, m);
      c.setRGB(this.acol[3 * i] / 255, this.acol[3 * i + 1] / 255, this.acol[3 * i + 2] / 255);
      this.shafts.setColorAt(count, c);
      this.heads.setColorAt(count, c);
      count++;
    }
    for (const mesh of [this.shafts, this.heads]) {
      mesh.count = count;
      mesh.instanceMatrix.needsUpdate = true;
      if (mesh.instanceColor) mesh.instanceColor.needsUpdate = true;
    }
  }

  // Every track alive at frame t, from its first frame to t; older segments fade toward the background.
  showTracks(t) {
    const T = this.meta.frames, N = this.meta.tracks, tail = TAIL;
    const g = this.trails.geometry;
    const pos = g.attributes.instanceStart.data, col = g.attributes.instanceColorStart.data;
    const P = pos.array, C = col.array;
    let k = 0;
    for (let i = 0; i < N; i++) {
      const at = (f) => 3 * (i * T + f);
      if (Number.isNaN(this.tracks[at(t)])) continue;
      const rgb = [0, 1, 2].map((c) => this.tcol[3 * i + c] / 255);
      for (let f = t; f > Math.max(0, t - tail); f--) {
        const p = at(f), o = at(f - 1);
        if (Number.isNaN(this.tracks[o])) break;
        P.set([this.tracks[p], -this.tracks[p + 1], -this.tracks[p + 2], this.tracks[o], -this.tracks[o + 1], -this.tracks[o + 2]], 6 * k);
        const fade = (age) => rgb.map((c) => c + (1 - c) * Math.min(1, age / tail) * 0.85);
        C.set([...fade(t - f), ...fade(t - f + 1)], 6 * k);
        k++;
      }
    }
    pos.needsUpdate = col.needsUpdate = true;
    g.instanceCount = k;
    this.trails.visible = k > 0;
  }

  render() {
    this.controls.update();
    this.renderer.clear();
    this.renderer.render(this.scene, this.camera);
    this.renderer.clearDepth();
    this.renderer.render(this.overlay, this.camera);
  }
}

// One viewer: tabs of clips, the input video with the 3D view, and an optional comparison video.
function setupViewer(root, clips, first, describe) {
  const input = root.querySelector('video[data-view="input"]');
  const compare = root.querySelector('video[data-view="compare"]');
  const videos = [input, compare].filter(Boolean);
  const stage3d = root.querySelector('[data-stage3d]');
  const info = root.querySelector('[data-clip-info]');
  const tabs = root.querySelector('[data-tabs]');
  const modes = root.querySelector('[data-modes]');
  let shown = 0;  // the input frame on screen, which the point cloud must match
  let visible = false;
  let clip = first;
  let player = null;
  try {
    player = new CloudPlayer(root.querySelector('[data-cloud]'), input);
  } catch {
    root.querySelector('[data-cloud]').textContent = '3D view needs WebGL.';
  }
  if (player && modes) player.mode = modes.querySelector('[aria-pressed="true"]').dataset.mode;

  for (const [key, c] of Object.entries(clips)) {
    const b = document.createElement('button');
    b.type = 'button';
    b.className = 'chip';
    b.role = 'tab';
    b.dataset.clip = key;
    b.textContent = c.title;
    tabs.append(b);
  }

  let started = false;
  async function load() {
    started = true;
    const name = clip;
    for (const v of videos) {
      v.poster = `assets/video/${name}_${v.dataset.view}.jpg`;
      v.src = `assets/video/${name}_${v.dataset.view}.mp4`;
    }
    info.innerHTML = describe(clips[name]);
    for (const b of tabs.children) b.setAttribute('aria-selected', String(b.dataset.clip === name));
    const ready = Promise.all(videos.map((v) => new Promise((r) => v.addEventListener('canplay', r, { once: true }))));
    // iOS loads no video data until play() is called, so canplay would never come without this.
    if (visible) videos.forEach((v) => v.play().catch(() => {}));
    if (player) {
      // A slower, older request must not overwrite the clip picked after it.
      await player.fetchClip(name);
      if (name !== clip) return;
      await player.load(name);
      layout();
    }
    await ready;
    if (name !== clip) return;
    videos.forEach((v) => { v.currentTime = 0; if (visible) v.play().catch(() => {}); });
  }

  // Input and 3D view side by side (or input above, for wide frames); stacked on narrow screens.
  function layout() {
    if (!player?.meta) return;
    const { wide, video: [vw, vh] } = player.meta.layout;
    const narrow = !wide && root.clientWidth < 640;
    stage3d.classList.toggle('wide', wide);
    stage3d.classList.toggle('narrow', narrow);
    stage3d.style.gridTemplateColumns = wide || narrow ? '1fr' : `${vw}fr ${1600 - vw}fr`;
    stage3d.style.gridTemplateRows = wide ? `${vh}fr ${2 * vh}fr` : narrow ? 'auto auto' : '1fr';
    stage3d.style.aspectRatio = wide ? `1600 / ${3 * vh}` : narrow ? 'auto' : `1600 / ${vh}`;
  }
  new ResizeObserver(layout).observe(root);

  // The clips have the same frames: restart the comparison when the input video loops.
  if (compare) {
    input.addEventListener('seeked', () => {
      if (input.currentTime < 0.1) compare.currentTime = 0;
    });
  }
  tabs.addEventListener('click', (e) => {
    const b = e.target.closest('[data-clip]');
    if (b && b.dataset.clip !== clip) { clip = b.dataset.clip; load(); }
  });
  if (modes && player) {
    modes.addEventListener('click', (e) => {
      const b = e.target.closest('[data-mode]');
      if (!b) return;
      for (const x of modes.querySelectorAll('[data-mode]')) x.setAttribute('aria-pressed', String(x === b));
      if (player.meta) player.setMode(b.dataset.mode);
      else player.mode = b.dataset.mode;
    });
  }
  if (player) {
    // Follow the frame actually presented, where the browser reports it.
    const exact = 'requestVideoFrameCallback' in input;
    const onFrame = (now, m) => {
      if (player.meta) shown = Math.round(m.mediaTime * player.meta.fps);
      input.requestVideoFrameCallback(onFrame);
    };
    if (exact) input.requestVideoFrameCallback(onFrame);
    const tick = () => {
      if (visible) {
        if (player.points) player.points.visible = input.readyState >= 2;
        if (player.meta && input.readyState >= 2) {
          const { frames, fps } = player.meta;
          if (!exact) shown = Math.floor(input.currentTime * fps + 1e-3);
          player.show(Math.min(frames - 1, shown));
        }
        player.render();
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }
  // Render and play only while the viewer is on screen: two WebGL views and their videos share the page.
  new IntersectionObserver(([e]) => {
    visible = e.isIntersecting;
    for (const v of videos) {
      if (!visible) v.pause();
      else if (v.src) v.play().catch(() => {});
    }
  }).observe(root);
  // A tap starts the videos where the browser blocks autoplay (e.g. iOS Low Power Mode).
  root.addEventListener('pointerup', () => {
    if (visible) for (const v of videos) if (v.paused && v.src) v.play().catch(() => {});
  });
  // Fetch the clip only as the viewer nears the screen, so the page's first view loads first.
  const near = new IntersectionObserver(([e]) => {
    if (!e.isIntersecting) return;
    near.disconnect();
    if (!started) load();
  }, { rootMargin: '600px 0px' });
  near.observe(root);
}

const bench = document.querySelector('[data-viewer="benchmarks"]');
if (bench) {
  setupViewer(bench, BENCHMARKS, 'droid', (c) => {
    const scores = c.scores.map((s, i) => (i === 0 ? `<span class="ff">${NAMES[i]} ${s}</span>` : `${NAMES[i]} ${s}`));
    return `<span>${c.domain} &middot; ${c.depth}</span><span class="metric-pair">${c.metric}: ${scores.join(' &middot; ')}</span>`;
  });
}
const wild = document.querySelector('[data-viewer="wild"]');
if (wild) setupViewer(wild, WILD, 'breakdance', (c) => `<span>${c.source} &middot; ${c.depth}</span>`);

// Play the looping videos only while they are on screen.
const io = new IntersectionObserver((entries) => {
  for (const e of entries) {
    if (e.isIntersecting) e.target.play().catch(() => {});
    else e.target.pause();
  }
}, { threshold: 0.25 });
document.querySelectorAll('video[data-autoplay]').forEach((v) => io.observe(v));

// Phones: the teaser's 3D trails go under the input, as a second copy of the video kept in step with it.
const teaser = document.querySelector('.teaser');
const trails = teaser?.querySelector('.teaser-trails');
if (trails) {
  const main = teaser.querySelector('video:not(.teaser-trails)');
  const phone = matchMedia('(max-width: 40rem)');
  const sync = () => { if (Math.abs(trails.currentTime - main.currentTime) > 0.1) trails.currentTime = main.currentTime; };
  const split = () => {
    teaser.classList.toggle('split', phone.matches);
    if (!phone.matches) { trails.pause(); return; }
    if (!trails.src) trails.src = trails.dataset.src;
    sync();
    if (!main.paused) trails.play().catch(() => {});
  };
  main.addEventListener('play', () => { if (phone.matches) { sync(); trails.play().catch(() => {}); } });
  main.addEventListener('pause', () => trails.pause());
  main.addEventListener('seeked', () => { if (phone.matches) sync(); });
  main.addEventListener('timeupdate', () => { if (phone.matches) sync(); });
  phone.addEventListener('change', split);
  split();
}

const copy = document.querySelector('[data-copy]');
if (copy) {
  copy.addEventListener('click', async () => {
    try {
      await navigator.clipboard.writeText(document.querySelector('#bibtex').textContent);
      copy.textContent = 'Copied';
    } catch {
      copy.textContent = 'Select and copy';
    }
    setTimeout(() => { copy.textContent = 'Copy'; }, 1500);
  });
}
