import {
  AfterViewInit, Component, ElementRef, EventEmitter, Input, NgZone, OnChanges, OnDestroy, Output, SimpleChanges, ViewChild, effect, inject,
} from '@angular/core';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { ConvexGeometry } from 'three/examples/jsm/geometries/ConvexGeometry.js';
import { mergeVertices, mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import { environment } from '../../../../environments/environment';
import { SkinData, SkinFrame } from '../../../core/models/sign.model';
import { AvatarLook, AvatarLookService } from '../../../core/services/avatar-look.service';

// finger radius for a palm (wrist -> middle knuckle) of PALM_MM: the 'earlier look' (lab hands/better.html),
// chosen 2026-12-27 in lab fingers2 ('Earlier look + fixed thumb + guard rails')
const FINGER_MM = 10, PALM_MM = 90;
// The body tracker's depth is exaggerated ~4-5x (nose ~1.8 shoulder-widths in
// front of the shoulders instead of ~0.4), so depth is taken relative to the
// shoulders and scaled down to body proportions.
const POSE_DEPTH = 0.22;
// hand length (wrist -> middle fingertip) as a share of the face mesh's height: about equal in adults
const HAND_PER_FACE = 1.0;
const PALM_PER_FACE = 0.53 * HAND_PER_FACE;   // palm (wrist -> middle knuckle) is ~0.53 of the hand's length

let meshAssets: Promise<{ tris: number[][]; conn: Record<string, number[][]> }> | null = null;
function loadMeshAssets() {
  meshAssets ??= Promise.all([
    fetch('skin/face_triangles.json').then(r => r.json()),
    fetch('skin/face_connections.json').then(r => r.json()),
  ]).then(([tris, conn]) => ({ tris, conn }));
  return meshAssets;
}

type Hand = { g: THREE.Group; fingers: THREE.Mesh[]; tips: THREE.Mesh[]; nails: THREE.Mesh[]; palm: THREE.Mesh; pts: THREE.Vector3[] };

// Each finger as one smooth tapered tube: landmark chain and relative thickness at each point.
const FINGERS: { chain: number[]; r: number[]; ratio: number[] }[] = [
  // ratio = each bone's natural length as a fraction of the hand reference (wrist->middle knuckle),
  // used to clamp tracking errors so no finger can stretch or balloon (constrainHand).
  { chain: [1, 2, 3, 4], r: [1.28, 1.12, 1.0, 0.9], ratio: [0.50, 0.35, 0.28] },      // thumb
  { chain: [5, 6, 7, 8], r: [1.0, 0.93, 0.84, 0.76], ratio: [0.50, 0.30, 0.22] },      // index
  { chain: [9, 10, 11, 12], r: [1.04, 0.96, 0.86, 0.78], ratio: [0.55, 0.33, 0.24] },  // middle
  { chain: [13, 14, 15, 16], r: [0.98, 0.9, 0.81, 0.73], ratio: [0.50, 0.30, 0.22] },  // ring
  { chain: [17, 18, 19, 20], r: [0.86, 0.79, 0.71, 0.65], ratio: [0.42, 0.24, 0.20] }, // pinky
];

const sub3 = (a: THREE.Vector3, b: THREE.Vector3) => new THREE.Vector3().subVectors(a, b);
const unit3 = (a: THREE.Vector3, b: THREE.Vector3) => sub3(a, b).normalize();
const PALM_PTS = [0, 1, 2, 5, 9, 13, 17];
const CHAIN: Record<string, number[]> = { thumb: [1, 2, 3, 4], index: [5, 6, 7, 8], middle: [9, 10, 11, 12], ring: [13, 14, 15, 16], little: [17, 18, 19, 20] };
const RADII: Record<string, number[]> = { thumb: FINGERS[0].r, index: FINGERS[1].r, middle: FINGERS[2].r, ring: FINGERS[3].r, little: FINGERS[4].r };

/** The palm side: the side the fingers bend toward (fingers rarely bend backwards). */
function palmSide(P: THREE.Vector3[]): { n: THREE.Vector3; palmar: THREE.Vector3 } {
  const n = new THREE.Vector3().crossVectors(sub3(P[5], P[0]), sub3(P[17], P[0])).normalize();
  let s = 0;
  for (const k of ['index', 'middle', 'ring', 'little']) { const c = CHAIN[k]; s += sub3(P[c[3]], P[c[0]]).dot(n) + sub3(P[c[2]], P[c[1]]).dot(n); }
  return { n, palmar: s >= 0 ? n.clone() : n.clone().negate() };
}

// Guard rail 1: every finger keeps a real hand's length order. Visible length (knuckle -> tip; the thumb from
// its knuckle) as a share of the middle finger; the middle finger itself 0.9-1.1 of the palm. A finger outside
// its range is rescaled from its own knuckle, so its angles and knuckle stay as tracked (lab fingers2/fingers3:
// the tracker made BIRTHDAY's index longer than its middle, and every thumb too long).
const RAILS: Record<string, [number, number]> = { index: [0.86, 0.94], ring: [0.92, 0.98], little: [0.72, 0.80], thumb: [0.56, 0.66] };
function fingerLen(P: THREE.Vector3[], k: string): number {
  const c = k === 'thumb' ? [2, 3, 4] : CHAIN[k]; let t = 0;
  for (let i = 0; i < c.length - 1; i++) t += P[c[i]].distanceTo(P[c[i + 1]]);
  return t;
}
function rescaleFinger(P: THREE.Vector3[], k: string, f: number): void {
  const c = k === 'thumb' ? [2, 3, 4] : CHAIN[k];
  let prev = P[c[0]].clone(), cur = P[c[0]].clone();
  for (let i = 1; i < c.length; i++) { const d = sub3(P[c[i]], prev); prev = P[c[i]].clone(); cur = cur.clone().addScaledVector(d, f); P[c[i]].copy(cur); }
}
function guardRails(T: THREE.Vector3[]): THREE.Vector3[] {
  const P = T.map(v => v.clone()), palm = P[9].distanceTo(P[0]), mid = fingerLen(P, 'middle');
  const m = Math.min(1.1 * palm, Math.max(0.9 * palm, mid));
  if (mid > 1e-6 && m !== mid) rescaleFinger(P, 'middle', m / mid);
  for (const [k, [lo, hi]] of Object.entries(RAILS)) {
    const L = fingerLen(P, k) / m;
    if (L > 1e-6 && L < lo) rescaleFinger(P, k, lo / L); else if (L > hi) rescaleFinger(P, k, hi / L);
  }
  return P;
}

// Guard rail 2: fingers can touch the palm but not pass through it (fists: CAN, WORK, YES...). A joint inside
// the palm's outline closer than (palm half-thickness + its finger's radius) rests on the palm side; then the
// finger's bone lengths are restored from its knuckle.
function inPoly(x: number, y: number, poly: number[][]): boolean {
  let ins = false;
  for (let i = 0, j = poly.length - 1; i < poly.length; j = i++) {
    const [xi, yi] = poly[i], [xj, yj] = poly[j];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) ins = !ins;
  }
  return ins;
}
function noPassThrough(T: THREE.Vector3[], r: number): THREE.Vector3[] {
  const P = T.map(v => v.clone()), { palmar } = palmSide(P);
  const c = PALM_PTS.reduce((v, j) => v.add(P[j].clone()), new THREE.Vector3()).multiplyScalar(1 / PALM_PTS.length);
  const yAx = unit3(P[9], P[0]), xAx = new THREE.Vector3().crossVectors(yAx, palmar).normalize();
  const to2 = (v: THREE.Vector3) => { const q = sub3(v, c); return [q.dot(xAx), q.dot(yAx)]; };
  const poly = [0, 2, 5, 9, 13, 17].map(j => to2(P[j])), half = r * 0.95;
  for (const k of Object.keys(CHAIN)) {
    const c4 = CHAIN[k], R = RADII[k], lens = [1, 2, 3].map(i => P[c4[i]].distanceTo(P[c4[i - 1]]));
    for (let pass = 0; pass < 2; pass++) {
      for (let i = k === 'thumb' ? 2 : 1; i < 4; i++) {
        const j = c4[i], [x, y] = to2(P[j]);
        if (!inPoly(x, y, poly)) continue;
        const d = sub3(P[j], c).dot(palmar), need = half + R[i] * r;
        if (d < need) P[j].addScaledVector(palmar, need - d);
      }
      for (let i = 1; i < 4; i++) P[c4[i]].copy(P[c4[i - 1]].clone().addScaledVector(unit3(P[c4[i]], P[c4[i - 1]]), lens[i - 1]));
    }
  }
  return P;
}

/** The thumb pad as part of the palm itself: hull seeds along the thumb's base bone, swelling on the palm side. */
function thumbPadSeeds(P: THREE.Vector3[], r: number): { q: THREE.Vector3; R: number; flat: number }[] {
  const { palmar } = palmSide(P), centrePalm = P[0].clone().lerp(P[9], 0.45).lerp(P[5], 0.2);
  return [0.25, 0.55, 0.85].map((t, i) => ({ q: P[1].clone().lerp(P[2], t).lerp(centrePalm, 0.38 - i * 0.08).addScaledVector(palmar, r * 0.35), R: r * (1.35 - i * 0.12), flat: 0.9 }));
}
/** Rounded palm: the hull of a ball of points around each palm landmark and the thumb pad, kept within a small
 * allowance of the palm's own plane (no bloating when tracking puts palm points at different depths). Vertex
 * colours are a MULTIPLIER on the skin tone: 1 on the back of the hand (exactly the fingers' tone), a light
 * pinkish tint only on the real palm side -- so it follows whatever skin tone the learner picked. */
const PALM_TINT = new THREE.Color(0.985, 0.92, 0.9);
function hullPalm(P: THREE.Vector3[], r: number, extra: { q: THREE.Vector3; R: number; flat: number }[]): THREE.BufferGeometry {
  const n = new THREE.Vector3().crossVectors(sub3(P[5], P[0]), sub3(P[17], P[0])).normalize();
  const c = PALM_PTS.reduce((v, j) => v.add(P[j].clone()), new THREE.Vector3()).multiplyScalar(1 / PALM_PTS.length);
  const t1 = unit3(P[5], P[17]), t2 = new THREE.Vector3().crossVectors(n, t1).normalize(), lim = r * 0.35;
  const seeds = PALM_PTS.map(j => ({ q: P[j].clone().lerp(c, j === 0 ? 0.1 : 0.02), R: r * (j === 0 ? 1.3 : j === 1 || j === 2 ? 1.15 : 1.05), flat: 0.85 }))
    .concat(extra)
    .map(sd => { const off = sub3(sd.q, c).dot(n), cl = Math.max(-lim, Math.min(lim, off)); return { ...sd, q: sd.q.clone().addScaledVector(n, cl - off), flat: Math.min(sd.flat, 0.85) }; });
  const pts: THREE.Vector3[] = [];
  for (const { q, R, flat } of seeds) for (let a = 0; a < 16; a++) for (const e of [-0.88, -0.6, -0.25, 0.25, 0.6, 0.88]) {
    const th = (a / 16) * Math.PI * 2, ring = Math.sqrt(1 - e * e);
    pts.push(q.clone().addScaledVector(t1, Math.cos(th) * ring * R).addScaledVector(t2, Math.sin(th) * ring * R).addScaledVector(n, e * R * flat));
  }
  const hull = new ConvexGeometry(pts); hull.deleteAttribute('normal'); hull.deleteAttribute('uv');
  const g = mergeVertices(hull, 1e-4); g.computeVertexNormals();
  const { palmar } = palmSide(P), pos = g.getAttribute('position') as THREE.BufferAttribute, col = new Float32Array(pos.count * 3), v = new THREE.Vector3();
  const white = new THREE.Color(1, 1, 1);
  for (let i = 0; i < pos.count; i++) {
    v.fromBufferAttribute(pos, i).sub(c);
    const t = Math.min(1, Math.max(0, v.dot(palmar) / (r * 1.6))), cc = white.clone().lerp(PALM_TINT, t * t);
    col[i * 3] = cc.r; col[i * 3 + 1] = cc.g; col[i * 3 + 2] = cc.b;
  }
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  return g;
}

/** A smooth tube through `pts` whose radius follows `radii` (one per point). */
function taperedTube(pts: THREE.Vector3[], radii: number[], segs = 18, around = 12): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
  const frames = curve.computeFrenetFrames(segs, false);
  const pos: number[] = [], nor: number[] = [], idx: number[] = [];
  for (let i = 0; i <= segs; i++) {
    const t = i / segs, p = curve.getPointAt(t), N = frames.normals[i], B = frames.binormals[i];
    const f = t * (radii.length - 1), k = Math.min(radii.length - 2, Math.floor(f));
    const r = radii[k] + (radii[k + 1] - radii[k]) * (f - k);
    for (let j = 0; j < around; j++) {
      const a = (j / around) * Math.PI * 2, cx = Math.cos(a), cy = Math.sin(a);
      const n = new THREE.Vector3().addScaledVector(N, cx).addScaledVector(B, cy).normalize();
      pos.push(p.x + n.x * r, p.y + n.y * r, p.z + n.z * r); nor.push(n.x, n.y, n.z);
    }
  }
  for (let i = 0; i < segs; i++) for (let j = 0; j < around; j++) {
    const a = i * around + j, b = i * around + (j + 1) % around, c = (i + 1) * around + j, d = (i + 1) * around + (j + 1) % around;
    idx.push(a, b, c, b, d, c);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  g.setIndex(idx);
  return g;
}

// ---- Detailed hand (gallery version D) ------------------------------------------------
// A finger as ONE blended piece: each phalanx a smooth tapered tube, joints and tip
// rounded with spheres, then the whole thing welded (mergeVertices) and re-normalled so
// it reads as a continuous finger, with a gentle bulge only at the base knuckle. UVs are
// kept throughout so the skin bump maps along it. (Ported from lab hands/gallery.html.)
const SPHERE_UV = new THREE.SphereGeometry(1, 16, 12);
function uvBall(p: THREE.Vector3, r: number): THREE.BufferGeometry {
  const g = SPHERE_UV.clone();   // keep uv -- the bump map needs it, and all merged parts must match attributes
  g.applyMatrix4(new THREE.Matrix4().makeScale(r, r, r).premultiply(new THREE.Matrix4().makeTranslation(p.x, p.y, p.z)));
  return g;
}
function uvTube(pts: THREE.Vector3[], radii: number[], segs: number, around: number): THREE.BufferGeometry {
  const curve = new THREE.CatmullRomCurve3(pts, false, 'centripetal');
  const frames = curve.computeFrenetFrames(segs, false);
  const pos: number[] = [], nor: number[] = [], uvs: number[] = [], idx: number[] = [];
  for (let i = 0; i <= segs; i++) {
    const t = i / segs, p = curve.getPointAt(t), N = frames.normals[i], B = frames.binormals[i];
    const f = t * (radii.length - 1), k = Math.min(radii.length - 2, Math.floor(f));
    const r = radii[k] + (radii[k + 1] - radii[k]) * (f - k);
    for (let j = 0; j <= around; j++) {
      const a = (j / around) * Math.PI * 2;
      const n = new THREE.Vector3().addScaledVector(N, Math.cos(a)).addScaledVector(B, Math.sin(a)).normalize();
      pos.push(p.x + n.x * r, p.y + n.y * r, p.z + n.z * r); nor.push(n.x, n.y, n.z); uvs.push(j / around, t);
    }
  }
  const ring = around + 1;
  for (let i = 0; i < segs; i++) for (let j = 0; j < around; j++) {
    const a = i * ring + j, b = i * ring + j + 1, c = (i + 1) * ring + j, d = (i + 1) * ring + j + 1;
    idx.push(a, b, c, b, d, c);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uvs, 2));
  g.setIndex(idx);
  return g;
}
function fingerDetailed(pts: THREE.Vector3[], radii: number[], knuckle: boolean): THREE.BufferGeometry {
  const parts: THREE.BufferGeometry[] = [];
  for (let i = 0; i < pts.length - 1; i++)
    parts.push(uvTube([pts[i], pts[i].clone().lerp(pts[i + 1], 0.5), pts[i + 1]], [radii[i], (radii[i] + radii[i + 1]) / 2, radii[i + 1]], 5, 16));
  for (let i = 1; i < pts.length - 1; i++) parts.push(uvBall(pts[i], radii[i] * 0.96));   // knuckles
  parts.push(uvBall(pts[pts.length - 1], radii[radii.length - 1] * 0.95));                 // tip
  if (knuckle) parts.push(uvBall(pts[0].clone().lerp(pts[1], 0.15), radii[0] * 1.04));     // base-knuckle bulge (not the thumb)
  const m = mergeVertices(mergeGeometries(parts, false)!, 1e-3);
  m.computeVertexNormals();
  return m;
}
// A fingernail: a small curved plate over the back (dorsal side) of the last phalanx.
function nailPlate(dip: THREE.Vector3, tip: THREE.Vector3, dn: THREE.Vector3, w: THREE.Vector3, rad: number): THREE.BufferGeometry {
  const nLen = 6, nAr = 7, arc = 0.6, u = new THREE.Vector3().subVectors(tip, dip).normalize();
  const base = dip.clone().lerp(tip, 0.44), len = base.distanceTo(tip), pos: number[] = [], nor: number[] = [], idx: number[] = [];
  for (let i = 0; i <= nLen; i++) {
    const s = i / nLen, center = base.clone().addScaledVector(u, s * len), half = arc * (0.72 + 0.28 * Math.sin(s * Math.PI));
    for (let j = 0; j <= nAr; j++) {
      const ang = (j / nAr * 2 - 1) * half, rn = dn.clone().multiplyScalar(Math.cos(ang)).addScaledVector(w, Math.sin(ang)).normalize();
      const p = center.clone().addScaledVector(rn, rad * 1.03); pos.push(p.x, p.y, p.z); nor.push(rn.x, rn.y, rn.z);
    }
  }
  const ring = nAr + 1;
  for (let i = 0; i < nLen; i++) for (let j = 0; j < nAr; j++) {
    const a = i * ring + j, b = i * ring + j + 1, c = (i + 1) * ring + j, d = (i + 1) * ring + j + 1;
    idx.push(a, c, b, b, c, d);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(nor, 3));
  g.setIndex(idx);
  return g;
}
// A small tiling bump: faint horizontal creases + fine pores, so skin isn't dead-flat.
let SKIN_BUMP: THREE.Texture | null = null;
function skinBump(): THREE.Texture {
  if (SKIN_BUMP) return SKIN_BUMP;
  const s = 256, cv = document.createElement('canvas'); cv.width = cv.height = s; const x = cv.getContext('2d')!;
  x.fillStyle = '#808080'; x.fillRect(0, 0, s, s); x.lineWidth = 1; x.strokeStyle = 'rgba(255,255,255,0.4)';
  for (let k = 0; k < 24; k++) { x.beginPath(); for (let px = 0; px <= s; px += 4) { const py = k * s / 24 + Math.sin(px / 20 + k) * 4; px ? x.lineTo(px, py) : x.moveTo(px, py); } x.stroke(); }
  x.fillStyle = 'rgba(0,0,0,0.3)'; for (let k = 0; k < 800; k++) { x.beginPath(); x.arc(Math.random() * s, Math.random() * s, Math.random() * 0.8 + 0.3, 0, 7); x.fill(); }
  const t = new THREE.CanvasTexture(cv); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.repeat.set(3, 9); t.anisotropy = 4;
  return (SKIN_BUMP = t);
}
type Eye = { g: THREE.Group; ball: THREE.Mesh; iris: THREE.Mesh; pupil: THREE.Mesh; corners: [number, number]; ring: number[] };

// Face-mesh landmarks: eye corners, the 10 iris points (468-477), brow lines.
const EYES: { corners: [number, number]; ring: number[] }[] = [
  { corners: [33, 133], ring: [468, 469, 470, 471, 472] },
  { corners: [362, 263], ring: [473, 474, 475, 476, 477] },
];
const BROWS = [
  { upper: [70, 63, 105, 66, 107], lower: [46, 53, 52, 65, 55] },
  { upper: [300, 293, 334, 296, 336], lower: [276, 283, 282, 295, 285] },
];
const LIP = new THREE.Color('#b5636a');
// upper eyelids (corner to corner), for lashes
const LIDS = [[33, 246, 161, 160, 159, 158, 157, 173, 133], [362, 398, 384, 385, 386, 387, 388, 466, 263]];

/**
 * v3: face and/or hands as shaded 3D skin, floating on their own (no body).
 * The face is the tracker's 478-point mesh as a surface; each hand is
 * tapered finger segments on a solid palm, shaped from its 3D landmarks and
 * placed where it is in the video.
 *
 * Data: `word` loads a sign's example skin (GET /signs/{word}/skin), or
 * `data` passes one directly (the learner's own attempt). Timing follows the
 * <video> inside `videoHost` when given, else its own clock at `speed`.
 * `show` picks hands only, face only, or both, and frames the view on them.
 * Emits `available` = false when there is nothing to show.
 */
@Component({
  selector: 'app-sign-skin',
  standalone: true,
  template: `
    <div class="relative rounded-xl overflow-hidden border border-border/50" [style.aspect-ratio]="aspect" style="background: radial-gradient(circle at 50% 35%, #2c2a38, #121118);">
      <canvas #canvasRef class="w-full h-full block cursor-grab active:cursor-grabbing" style="touch-action: none"></canvas>
      <span class="absolute top-2 left-2 text-[11px] font-medium text-white/80 bg-black/35 px-2 py-0.5 rounded-md pointer-events-none">{{ label }}</span>
      @if (state === 'loading') {
        <div class="absolute inset-0 flex items-center justify-center text-white/60 text-xs">Loading 3D…</div>
      } @else if (state === 'none') {
        <div class="absolute inset-0 flex items-center justify-center text-white/60 text-xs px-6 text-center">{{ emptyText }}</div>
      } @else if (state === 'error') {
        <div class="absolute inset-0 flex items-center justify-center text-white/60 text-xs px-6 text-center">Couldn't load the 3D view. Reload the page to try again.</div>
      }
      <button (click)="resetView()" class="absolute bottom-2 right-2 text-[11px] font-semibold px-2.5 py-1 rounded-full bg-white/90 text-[#2b2433]">Front view</button>
    </div>
  `,
})
export class SignSkinComponent implements AfterViewInit, OnChanges, OnDestroy {
  @Input() word = '';
  @Input() data: SkinData | null = null;
  @Input() videoHost: HTMLElement | null = null;
  @Input() show: 'all' | 'hands' | 'face' = 'all';
  @Input() speed = 1;
  @Input() label = 'Face and hands (3D)';
  @Input() aspect = '4/3';
  @Input() emptyText = 'Nothing to show in 3D for this one.';
  @Output() available = new EventEmitter<boolean>();
  /** v5: the frame being shown (whole frames only, emitted when it changes) -- e.g. to highlight
   * which sign of a sentence is playing. */
  @Output() position = new EventEmitter<number>();
  private lastEmitted = -1;
  @ViewChild('canvasRef') private canvasRef!: ElementRef<HTMLCanvasElement>;

  state: 'loading' | 'ready' | 'none' | 'error' = 'loading';

  private zone = inject(NgZone);
  private renderer: THREE.WebGLRenderer | null = null;
  private scene = new THREE.Scene();
  private camera = new THREE.PerspectiveCamera(30, 4 / 3, 1, 100000);
  private controls: OrbitControls | null = null;
  private raf = 0;
  private resizeObs: ResizeObserver | null = null;
  private skin: SkinData | null = null;
  /** per frame: the nearest frame that has hands / a face (held when tracking missed one) */
  private nearHands: number[] = [];
  private nearFace: number[] = [];
  private scales = [1, 1];
  private frameBox = { cx: 0, cy: 0, size: 100 };
  private clockStart = performance.now();
  private loadToken = 0;
  private ready = false;
  /** hands close-up: the point the view is centred on, eased toward the hands each frame */
  private followAt: THREE.Vector3 | null = null;
  /** two hands far apart: one half of the view per hand (left/right on screen) */
  private split = false;
  private sideAt: (THREE.Vector3 | null)[] = [null, null];
  private sideCam = new THREE.PerspectiveCamera(30, 1, 1, 100000);

  private skinMat = new THREE.MeshPhysicalMaterial({ color: new THREE.Color('#d29c74'), roughness: 0.5, metalness: 0,
    sheen: 0.5, sheenColor: new THREE.Color('#ffd2b8'), sheenRoughness: 0.6, bumpMap: skinBump(), bumpScale: 1 });
  // the palm: exactly the finger skin (kept in sync in applyLook) x a palm-side tint (vertex colours)
  private palmMat = this.skinMat.clone();
  // fingernails: a lighter version of the skin tone (set in applyLook), slightly glossy
  private nailMat = new THREE.MeshPhysicalMaterial({ color: new THREE.Color('#f0c7ad'), roughness: 0.2, metalness: 0, clearcoat: 0.7, clearcoatRoughness: 0.3 });
  private faceMat = new THREE.MeshPhysicalMaterial({ vertexColors: true, roughness: 0.55, metalness: 0,
    sheen: 0.4, sheenColor: new THREE.Color('#ffd2b8'), side: THREE.DoubleSide });
  private browMat = new THREE.MeshStandardMaterial({ color: new THREE.Color('#3b2a20'), roughness: 0.9 });
  private scleraMat = new THREE.MeshPhysicalMaterial({ color: new THREE.Color('#f1ece6'), roughness: 0.25, clearcoat: 0.6 });
  private irisMat = new THREE.MeshPhysicalMaterial({ color: new THREE.Color('#5a3a22'), roughness: 0.3, clearcoat: 0.8, side: THREE.DoubleSide });
  private pupilMat = new THREE.MeshBasicMaterial({ color: 0x0b0b0d, side: THREE.DoubleSide });
  private regions: { lips: Set<number>; brows: Set<number>; beard: Set<number> } = { lips: new Set(), brows: new Set(), beard: new Set() };
  private lashMat = new THREE.MeshStandardMaterial({ color: 0x15100e, roughness: 0.8 });
  private lashes: THREE.Mesh[] = [];
  private faceStyle: AvatarLook['face'] = 'neutral';
  private eyes: Eye[] = [];
  private brows: THREE.Mesh[] = [];
  private lookSvc = inject(AvatarLookService);
  private lookEffect = effect(() => this.applyLook(this.lookSvc.look()));
  private faceGeo = new THREE.BufferGeometry();
  private faceMesh: THREE.Mesh | null = null;
  private hands: Hand[] = [];

  ngAfterViewInit(): void {
    this.zone.runOutsideAngular(() => this.init());
  }

  ngOnChanges(ch: SimpleChanges): void {
    if (this.ready && (ch['word'] || ch['data'] || ch['show'])) this.load();
  }

  ngOnDestroy(): void {
    cancelAnimationFrame(this.raf);
    this.resizeObs?.disconnect();
    this.controls?.dispose();
    this.renderer?.dispose();
    this.hands.forEach(h => { h.palm.geometry.dispose(); h.fingers.forEach(f => f.geometry.dispose()); h.nails.forEach(f => f.geometry.dispose()); });
    this.faceGeo.dispose();
  }

  /** Play from the start again (own clock only). */
  restart(): void { this.clockStart = performance.now(); }

  resetView(): void {
    // face and hands: a long lens (narrow view from further back), so hands and face at different depths keep
    // their true size and place relative to each other, as in the video (a wide lens shrank and shifted the hands)
    const tele = this.show === 'all';
    this.camera.fov = tele ? 12 : 30;
    const b = this.frameBox, dist = b.size * (tele ? 2.1 * Math.tan(15 * Math.PI / 180) / Math.tan(6 * Math.PI / 180) : 2.3);
    // when following the hands, stand back from the hands themselves (they can be well in front of the body)
    const z = this.show === 'hands' && this.followAt ? this.followAt.z : 0;
    if (this.show === 'hands' && this.followAt) { b.cx = this.followAt.x; b.cy = this.followAt.y; }
    this.camera.position.set(b.cx, b.cy, z + dist);
    this.camera.near = dist / 50; this.camera.far = dist * 20; this.camera.updateProjectionMatrix();
    this.controls?.target.set(b.cx, b.cy, z);
    this.controls?.update();
  }

  private async init(): Promise<void> {
    const canvas = this.canvasRef.nativeElement;
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(window.devicePixelRatio || 1);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;  // soft reflected light all round
    this.scene.environmentIntensity = 0.3;  // a touch, so skin keeps its warm tone
    this.scene.add(new THREE.HemisphereLight(0xfff4ea, 0x3a3550, 0.9));
    const key = new THREE.DirectionalLight(0xffffff, 1.4); key.position.set(-0.6, 0.9, 1.2); this.scene.add(key);
    const rim = new THREE.DirectionalLight(0x9fb4ff, 0.7); rim.position.set(1, 0.2, -0.8); this.scene.add(rim);

    const { tris, conn } = await loadMeshAssets();
    this.regions = {
      lips: new Set(conn['FACE_LANDMARKS_LIPS'].flat()),
      brows: new Set([...conn['FACE_LANDMARKS_LEFT_EYEBROW'], ...conn['FACE_LANDMARKS_RIGHT_EYEBROW']].flat()),
      beard: this.regions.beard,
    };
    this.faceGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(478 * 3), 3));
    this.faceGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(478 * 3), 3));
    this.faceGeo.setIndex(tris.flat());
    this.faceMesh = new THREE.Mesh(this.faceGeo, this.faceMat);
    // its points move every frame: never skip drawing it based on where it was first drawn
    // (bug: after switching signs the face was culled and only the eyeballs showed)
    this.faceMesh.frustumCulled = false;
    this.scene.add(this.faceMesh);
    this.eyes = EYES.map(e => this.makeEye(e.corners, e.ring));
    this.brows = BROWS.map(() => { const m = new THREE.Mesh(new THREE.BufferGeometry(), this.browMat); this.scene.add(m); return m; });
    this.lashes = LIDS.map(() => { const m = new THREE.Mesh(new THREE.BufferGeometry(), this.lashMat); this.scene.add(m); return m; });
    this.applyLook(this.lookSvc.look());
    this.hands = [this.makeHand(), this.makeHand()];

    this.resizeObs = new ResizeObserver(() => this.resize());
    this.resizeObs.observe(canvas);
    this.resize();
    this.ready = true;
    await this.load();
    const loop = () => { this.raf = requestAnimationFrame(loop); this.render(); };
    loop();
  }

  private async load(): Promise<void> {
    const token = ++this.loadToken;
    this.skin = null;
    this.setState('loading');
    // nothing chosen yet (the page sets the sign a moment later): wait, don't report "none"
    if (!this.data && !this.word) return;
    let d: SkinData | null = this.data;
    let missing = false;
    // a busy page (several videos streaming) can drop a request: retry before giving up
    for (let attempt = 0; !d && !missing && this.word && attempt < 4; attempt++) {
      try {
        const r = await fetch(`${environment.apiBaseUrl}/signs/${encodeURIComponent(this.word)}/skin`);
        if (r.status === 404) missing = true;
        else if (r.ok) d = await r.json();
      } catch { /* network hiccup: retry */ }
      if (token !== this.loadToken) return;
      if (!d && !missing) await new Promise(res => setTimeout(res, 700 * (attempt + 1)));
    }
    if (token !== this.loadToken) return;
    if (!d && !missing) { this.setState('error'); return; }   // couldn't reach the server: say so, no fallback
    if (!d || !this.hasContent(d)) { this.setState('none'); return; }
    this.skin = d;
    const ff = d.frames.find(f => f.f)?.f;
    if (ff) {
      const noseBase = ff[2][1], chin = ff[152][1];
      this.regions.beard = new Set(ff.map((p, k) => (p[1] > noseBase + (chin - noseBase) * 0.08 && !this.regions.lips.has(k) ? k : -1)).filter(k => k >= 0));
      this.applyLook(this.lookSvc.look());
    }
    this.nearHands = this.nearest(d, f => f.h.some(Boolean));
    this.nearFace = this.nearest(d, f => !!f.f);
    this.scales = [0, 1].map(k => this.handScale(d!, k));
    // face and hands together: size each hand from the FACE (always well tracked), hand length ~ face height
    // (wrist -> middle fingertip ~ the face mesh's chin -> forehead). The on-screen palm estimate runs low
    // because palms are rarely seen flat-on: hands came out 10-25% too small next to the face.
    if (this.show === 'all') this.scales = this.scales.map((s0, k) => this.faceHandScale(d!, k) ?? s0);
    // ...and per frame: every hand's palm (wrist -> middle knuckle, which doesn't change when the hand curls) is
    // drawn at a real hand's share of the face. One scale for a whole clip left some signs' hands small: a story
    // joins different signers, and each signer's tracked hand comes out a different size.
    this.faceH = this.medianFaceHeight(d!);
    this.frame(d);
    this.clockStart = performance.now();
    this.setState('ready');
  }

  private hasContent(d: SkinData): boolean {
    const hands = d.frames.some(f => f.h.some(Boolean)), face = d.frames.some(f => f.f);
    return this.show === 'hands' ? hands : this.show === 'face' ? face : hands || face;
  }

  private setState(s: 'loading' | 'ready' | 'none' | 'error'): void {
    this.zone.run(() => {
      this.state = s;
      if (s === 'ready' || s === 'none') this.available.emit(s === 'ready');
    });
  }

  /** Skin tone, eye and brow colour, and surface style (AvatarLookService). */
  private applyLook(l: AvatarLook): void {
    const skin = new THREE.Color(l.skin), brow = new THREE.Color(l.brows);
    this.faceStyle = l.face;
    const lipMix = l.face === 'female' ? 0.78 : l.face === 'male' ? 0.25 : 0.4;
    this.skinMat.color.copy(skin);
    this.browMat.color.copy(brow);
    this.irisMat.color.set(l.eyes);
    const col = this.faceGeo.getAttribute('color') as THREE.BufferAttribute | undefined;
    if (col) {
      for (let i = 0; i < 478; i++) {
        const c = skin.clone();
        if (this.regions.lips.has(i)) c.multiplyScalar(0.82).lerp(LIP, lipMix);   // lips: a deeper, redder version of this skin tone
        else if (l.face === 'male' && this.regions.beard.has(i)) c.lerp(skin.clone().multiplyScalar(0.5).lerp(brow, 0.35), 0.55);  // stubble shadow
        else if (this.regions.brows.has(i)) c.lerp(brow, 0.25);
        col.setXYZ(i, c.r, c.g, c.b);
      }
      col.needsUpdate = true;
    }
    const style = { natural: { rough: 0.5, sheen: 0.5, coat: 0 }, clay: { rough: 0.85, sheen: 0.05, coat: 0 }, studio: { rough: 0.35, sheen: 0.3, coat: 0.35 } }[l.style];
    for (const m of [this.skinMat, this.faceMat]) {
      m.roughness = style.rough; m.sheen = style.sheen; m.clearcoat = style.coat; m.needsUpdate = true;
    }
    this.nailMat.color.copy(skin).lerp(new THREE.Color('#fff2e8'), 0.42);   // nails: a lighter version of the skin tone
    this.palmMat.copy(this.skinMat); this.palmMat.vertexColors = true; this.palmMat.needsUpdate = true;
  }

  private makeEye(corners: [number, number], ring: number[]): Eye {
    const g = new THREE.Group();
    const ball = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 18), this.scleraMat);
    const iris = new THREE.Mesh(new THREE.CircleGeometry(1, 28), this.irisMat);
    const pupil = new THREE.Mesh(new THREE.CircleGeometry(1, 20), this.pupilMat);
    g.add(ball, iris, pupil);
    this.scene.add(g);
    return { g, ball, iris, pupil, corners, ring };
  }

  /** Eyeballs behind the face's eye openings, iris and pupil where the tracker saw the iris. */
  private updateEyes(F: THREE.Vector3[], show: boolean): void {
    for (const e of this.eyes) e.g.visible = show;
    if (!show) return;
    const n = new THREE.Vector3().subVectors(F[263], F[33]).cross(new THREE.Vector3().subVectors(F[10], F[152])).normalize();
    if (n.z < 0) n.negate();   // face normal, toward the viewer
    const q = new THREE.Quaternion().setFromUnitVectors(new THREE.Vector3(0, 0, 1), n);
    for (const e of this.eyes) {
      const a = F[e.corners[0]], b = F[e.corners[1]];
      const w = a.distanceTo(b);
      const mid = a.clone().add(b).multiplyScalar(0.5);
      // iris centre, kept inside the eye opening (noisy webcam tracking can throw it outside)
      const c = F[e.ring[0]].clone();
      const off = c.clone().sub(mid);
      if (off.length() > w * 0.25) c.copy(mid).addScaledVector(off.normalize(), w * 0.25);
      // iris radius from the tracked ring, held to a human range (about 0.2 eye widths);
      // the raw ring jumps frame to frame on webcam video
      const measured = e.ring.slice(1).reduce((s, k) => s + F[k].distanceTo(F[e.ring[0]]), 0) / 4;
      const ir = Math.min(w * 0.24, Math.max(w * 0.17, measured || w * 0.2));
      const R = w * 0.58;
      e.ball.position.copy(c).addScaledVector(n, -R * 0.92);
      e.ball.scale.setScalar(R);
      // the eyeball's front is at +0.08 R: iris and pupil sit just in front of it (they used to be
      // behind / exactly on it, so the iris hid inside the ball and the pupil flickered)
      e.iris.position.copy(c).addScaledVector(n, R * 0.11); e.iris.quaternion.copy(q); e.iris.scale.setScalar(ir);
      e.pupil.position.copy(c).addScaledVector(n, R * 0.125); e.pupil.quaternion.copy(q); e.pupil.scale.setScalar(ir * 0.45);
    }
  }

  /** Upper lashes (female): a fine dark strip along each upper eyelid, tipped slightly out and up. */
  private updateLashes(F: THREE.Vector3[], show: boolean): void {
    this.lashes.forEach((m, k) => {
      m.visible = show && this.faceStyle === 'female';
      if (!m.visible) return;
      const n = new THREE.Vector3().subVectors(F[263], F[33]).cross(new THREE.Vector3().subVectors(F[10], F[152])).normalize();
      if (n.z < 0) n.negate();
      const up = new THREE.Vector3().subVectors(F[10], F[152]).normalize();
      const w = F[LIDS[k][0]].distanceTo(F[LIDS[k][LIDS[k].length - 1]]);
      const pts = LIDS[k].map((j, i, a) => F[j].clone().addScaledVector(n, w * 0.06).addScaledVector(up, w * 0.04 * Math.sin(Math.PI * i / (a.length - 1))));
      const radii = LIDS[k].map((_, i, a) => w * (0.018 + 0.03 * Math.sin(Math.PI * i / (a.length - 1)) * (0.6 + 0.4 * i / (a.length - 1))));
      m.geometry.dispose();
      m.geometry = taperedTube(pts, radii, 20, 8);
    });
  }

  /** Eyebrows: a soft tapered strip along the middle of each tracked brow. */
  private updateBrows(F: THREE.Vector3[], show: boolean): void {
    BROWS.forEach((b, k) => {
      const m = this.brows[k];
      m.visible = show;
      if (!show) return;
      const mid = b.upper.map((u, i) => F[u].clone().lerp(F[b.lower[i]], 0.5));
      const thick = b.upper.map((u, i) => F[u].distanceTo(F[b.lower[i]]));
      const curve = new THREE.CatmullRomCurve3(mid);
      const segs = 24, around = 8, pos: number[] = [], idx: number[] = [];
      const fw = F[263].distanceTo(F[33]);
      // lift off the skin along the face's own direction (not just toward the camera)
      const out = new THREE.Vector3().subVectors(F[263], F[33]).cross(new THREE.Vector3().subVectors(F[10], F[152])).normalize();
      if (out.z < 0) out.negate();
      const upDir = new THREE.Vector3().subVectors(F[10], F[152]).normalize();
      for (let i = 0; i <= segs; i++) {
        const t = i / segs, p = curve.getPoint(t), tan = curve.getTangent(t);
        const side = out.clone().cross(tan).normalize();
        // fuller at the inner end, tapering toward the tail
        const weight = this.faceStyle === 'female' ? 0.48 : this.faceStyle === 'male' ? 1.35 : 1;
        const r = weight * Math.max(thick[Math.min(4, Math.round(t * 4))] * 0.62, fw * 0.035) * (0.6 + 0.4 * Math.sin(Math.PI * Math.min(1, 0.15 + t * 0.95)));
        if (this.faceStyle === 'female') p.addScaledVector(upDir, Math.sin(Math.PI * Math.min(1, t * 1.25)) * fw * 0.04);   // an arch, peaking past the middle
        for (let j = 0; j < around; j++) {
          const a = (j / around) * Math.PI * 2;
          const v = p.clone().addScaledVector(side, Math.cos(a) * r).addScaledVector(out, Math.sin(a) * r * 0.5 + fw * 0.03);
          pos.push(v.x, v.y, v.z);
        }
      }
      for (let i = 0; i < segs; i++) for (let j = 0; j < around; j++) {
        const a = i * around + j, b2 = i * around + (j + 1) % around, c = (i + 1) * around + j, d = (i + 1) * around + (j + 1) % around;
        idx.push(a, c, b2, b2, c, d);
      }
      m.geometry.dispose();
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(pos, 3));
      g.setIndex(idx); g.computeVertexNormals();
      m.geometry = g;
    });
  }

  private makeHand(): Hand {
    const g = new THREE.Group();
    const sph = new THREE.SphereGeometry(1, 16, 12);
    const fingers = FINGERS.map(() => { const m = new THREE.Mesh(new THREE.BufferGeometry(), this.skinMat); g.add(m); return m; });
    const tips = FINGERS.map(() => { const m = new THREE.Mesh(sph, this.skinMat); g.add(m); return m; });  // rounded fingertips
    const nails = FINGERS.map(() => { const m = new THREE.Mesh(new THREE.BufferGeometry(), this.nailMat); g.add(m); return m; });
    const palm = new THREE.Mesh(new THREE.BufferGeometry(), this.palmMat); g.add(palm);  // palm: the finger skin x a palm-side tint
    this.scene.add(g);
    return { g, fingers, tips, nails, palm, pts: [] };
  }

  /** For each frame, the closest frame (earlier preferred) where `has` is true. */
  private nearest(d: SkinData, has: (f: SkinData['frames'][number]) => boolean): number[] {
    const ok = d.frames.map(has), out: number[] = [];
    for (let i = 0; i < ok.length; i++) {
      let best = i;
      if (!ok[i]) for (let k = 1; k < ok.length; k++) {
        if (i - k >= 0 && ok[i - k]) { best = i - k; break; }
        if (i + k < ok.length && ok[i + k]) { best = i + k; break; }
      }
      out.push(best);
    }
    return out;
  }

  /** A hand is "raised" (signing) when its wrist is above about the belly. */
  private raised(f: SkinData['frames'][number], h: number[][]): boolean {
    const p = f.p;
    if (!p) return true;
    const sw = Math.hypot(p[11][0] - p[12][0], p[11][1] - p[12][1]) || 1;
    return h[0][1] < (p[11][1] + p[12][1]) / 2 + 0.85 * sw;
  }

  /** 3D-shape units -> video pixels for a hand: its true size on video / in 3D.
   * The ratio is the video wrist->knuckle span over the (constant) 3D one, so it is
   * largest when the hand is flattest to the camera and shrinks under foreshortening
   * -- for signs where the hand points toward/away from the camera (e.g. "can") the
   * median collapses to a fraction of the truth and the hand is drawn tiny. The true
   * scale is the upper envelope, so take a high percentile of the least-foreshortened
   * frames rather than the median. */
  private faceH: number | null = null;
  private medianFaceHeight(d: SkinData): number | null {
    const fh: number[] = [];
    for (const f of d.frames) if (f.f) { let lo = Infinity, hi = -Infinity; for (const p of f.f) { lo = Math.min(lo, p[1]); hi = Math.max(hi, p[1]); } fh.push(hi - lo); }
    return fh.length >= 3 ? [...fh].sort((x, y) => x - y)[Math.floor(fh.length / 2)] : null;
  }

  private faceHandScale(d: SkinData, k: number): number | null {
    const fh: number[] = [], hl: number[] = [];
    for (const f of d.frames) {
      if (f.f) { let lo = Infinity, hi = -Infinity; for (const p of f.f) { lo = Math.min(lo, p[1]); hi = Math.max(hi, p[1]); } fh.push(hi - lo); }
      const w = f.w?.[k];
      if (w) hl.push(Math.hypot(w[12][0] - w[0][0], w[12][1] - w[0][1], w[12][2] - w[0][2]));
    }
    if (fh.length < 3 || hl.length < 3) return null;
    const med = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
    // the 3D hand's own length from its most open frames (a fist's wrist -> fingertip is short)
    const open = [...hl].sort((x, y) => x - y)[Math.floor(hl.length * 0.9)];
    return open > 1e-6 ? (HAND_PER_FACE * med(fh)) / open : null;
  }

  private handScale(d: SkinData, k: number): number {
    const r: number[] = [];
    for (const f of d.frames) {
      const h = f.h[k], w = f.w?.[k];
      if (!h || !w) continue;
      const a = Math.hypot(h[9][0] - h[0][0], h[9][1] - h[0][1]);
      const b = Math.hypot(w[9][0] - w[0][0], w[9][1] - w[0][1], w[9][2] - w[0][2]);
      if (b > 1e-6) r.push(a / b);
    }
    r.sort((x, y) => x - y);
    return r.length ? r[Math.min(r.length - 1, Math.floor(r.length * 0.9))] : 1;
  }

  /** Frame the view on what is shown (over the whole clip). */
  private frame(d: SkinData): void {
    let x0 = Infinity, y0 = Infinity, x1 = -Infinity, y1 = -Infinity;
    const add = (p: number[]) => { x0 = Math.min(x0, p[0]); x1 = Math.max(x1, p[0]); y0 = Math.min(y0, p[1]); y1 = Math.max(y1, p[1]); };
    if (this.show === 'face') for (const f of d.frames) f.f?.forEach(add);
    if (this.show === 'hands') {
      // close-up sized from the hand itself (wrist -> middle fingertip), and
      // following the hands as they move -- see follow(). Two hands far apart
      // get a split view, one half per hand, so neither ends up tiny.
      const lens: number[] = [], flats: number[] = [], spreads: number[] = [];
      let both = 0, any = 0;
      for (const f of d.frames) {
        const hs = f.h.filter(Boolean) as number[][][];
        // the hand's TRUE length (3D shape x its video scale): its flat on-screen length collapses when
        // the hand points at the camera (CAN, ME), which put the close-up far too close
        f.h.forEach((h, k) => {
          if (!h) return;
          const w = f.w?.[k], flat = Math.hypot(h[12][0] - h[0][0], h[12][1] - h[0][1]);
          // from the palm (wrist -> middle knuckle, ~0.53 of a hand's length), which doesn't shrink when the hand
          // makes a fist (CAN, S-hands) the way wrist -> fingertip does
          const real = w ? Math.hypot(w[9][0] - w[0][0], w[9][1] - w[0][1], w[9][2] - w[0][2]) * (this.scales[k] || 0) / 0.53 : 0;
          lens.push(Math.max(flat, real)); flats.push(flat);
        });
        if (hs.length) any++;
        if (hs.length === 2) { both++; spreads.push(Math.hypot(hs[0][9][0] - hs[1][9][0], hs[0][9][1] - hs[1][9][1])); }
      }
      const med = (a: number[]) => (a.sort((x, y) => x - y), a.length ? a[Math.floor(a.length / 2)] : 0);
      const handLen = Math.max(med(lens), 20), spread = med(spreads);
      // split by the on-screen layout (hands far apart as seen), zoom by the true hand size
      this.split = any > 0 && both / any >= 0.3 && spread > 2.6 * Math.max(med(flats), 20);
      // capped at 4 hand-lengths: a stray far-off detection must not shrink the hands
      // tighter than before so the hand dominates the panel (it's the key artifact),
      // sized from the hand itself so small and large signs fill the frame equally.
      this.frameBox = { cx: 0, cy: 0, size: this.split ? handLen * 1.6 : Math.min(Math.max(handLen * 1.8, spread + handLen * 1.1), handLen * 3.4) };
      this.followAt = null;
      this.sideAt = [null, null];
      this.resetView();
      return;
    }
    if (this.show === 'all') {
      // face and hands together, framed from the face: face in the top third,
      // signing space (down to about the chest) below it, the same for every
      // clip -- so "you" and "target" side by side are at the same height and size
      const hs: number[] = [], cx: number[] = [], cy: number[] = [];
      for (const f of d.frames) {
        if (!f.f) continue;
        const ys = f.f.map(p => p[1]), xs = f.f.map(p => p[0]);
        hs.push(Math.max(...ys) - Math.min(...ys)); cx.push((Math.max(...xs) + Math.min(...xs)) / 2); cy.push((Math.max(...ys) + Math.min(...ys)) / 2);
      }
      if (hs.length) {
        const med = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length / 2)];
        const fh = med(hs);
        const box = { cx: med(cx), cy: -(med(cy) + 0.95 * fh), size: 3.3 * fh };
        // ...but never cut a hand off: widen until the raised hands (95% of their points) fit, e.g. ACCIDENT's
        // hands start spread wide apart and one used to drift off the edge, so the target looked one-handed
        const dx: number[] = [], dy: number[] = [];
        for (const f of d.frames) for (const h of f.h) {
          if (!h || !this.raised(f, h)) continue;
          for (const p of h) { dx.push(Math.abs(p[0] - box.cx)); dy.push(Math.abs(-p[1] - box.cy)); }
        }
        if (dx.length) {
          // fit where the hands are 95% of the time, snugly (a long story's rare extremes zoomed everything out,
          // a looser fit cut ACCIDENT's wide start)
          const q95 = (a: number[]) => [...a].sort((x, y) => x - y)[Math.floor(a.length * 0.95)];
          box.size = Math.max(box.size, 2.0 * q95(dx), 2.0 * q95(dy));
        }
        this.frameBox = box;
        this.resetView();
        return;
      }
      for (const f of d.frames) f.h.forEach(h => { if (h && this.raised(f, h)) h.forEach(add); });
    }
    if (!isFinite(x0)) { x0 = 0; y0 = 0; x1 = d.width; y1 = d.height; }
    this.frameBox = { cx: (x0 + x1) / 2, cy: -(y0 + y1) / 2, size: Math.max(x1 - x0, y1 - y0, 40) };
    this.resetView();
  }

  private resize(): void {
    if (!this.renderer) return;
    const c = this.canvasRef.nativeElement, w = c.clientWidth, h = c.clientHeight;
    if (!w || !h) return;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  }

  /** Position in the clip, in frames (fractional): the followed video's time, or our own clock. */
  private framePos(d: SkinData): number {
    const fixed = new URLSearchParams(location.search).get('skinFrame');  // dev aid: hold one frame
    if (fixed !== null) return Math.min(d.n_frames - 1, Math.max(0, +fixed));
    const frac = new URLSearchParams(location.search).get('skinFrameFrac');  // dev aid: hold a fraction through the clip
    if (frac !== null) return Math.min(d.n_frames - 1, Math.max(0, +frac * (d.n_frames - 1)));
    const v = this.videoHost?.querySelector('video');
    const t = v && v.readyState >= 1 ? v.currentTime
      : ((performance.now() - this.clockStart) / 1000 * this.speed) % (d.n_frames / d.fps);
    return Math.min(d.n_frames - 1, Math.max(0, t * d.fps));
  }

  /** The frame as drawn at frame i (hands / face from the nearest frame that has them). */
  private frameAt(d: SkinData, i: number): SkinFrame {
    const fh = d.frames[this.nearHands[i] ?? i], ff = d.frames[this.nearFace[i] ?? i];
    return { ...d.frames[i], h: fh.h, w: fh.w, f: ff.f, p: d.frames[i].p ?? fh.p ?? ff.p };
  }

  /** Blend two frames so playback moves smoothly between recorded frames (learner clips are only
   * 10 fps). Parts present in only one of them are taken from the nearer frame. */
  private blend(a: SkinFrame, b: SkinFrame, t: number): SkinFrame {
    if (t <= 0.001) return a;
    const mix = (x: number[][] | null | undefined, y: number[][] | null | undefined) =>
      x && y && x.length === y.length ? x.map((p, k) => p.map((v, j) => v + (y[k][j] - v) * t)) : (t < 0.5 ? x : y) ?? null;
    const near = t < 0.5 ? a : b;
    return {
      ...near,
      h: [0, 1].map(k => mix(a.h[k], b.h[k])) as SkinFrame['h'],
      w: [0, 1].map(k => mix(a.w?.[k], b.w?.[k])) as SkinFrame['w'],
      p: mix(a.p, b.p) as SkinFrame['p'],
      f: mix(a.f, b.f) as SkinFrame['f'],
    };
  }

  private render(): void {
    if (!this.renderer) return;
    const d = this.skin;
    const showFace = this.show !== 'hands', showHands = this.show !== 'face';
    if (d && this.faceMesh) {
      const pos = this.framePos(d), i0 = Math.floor(pos), i1 = Math.min(d.n_frames - 1, i0 + 1);
      if (i0 !== this.lastEmitted && this.position.observed) { this.lastEmitted = i0; this.zone.run(() => this.position.emit(i0)); }
      const f = this.blend(this.frameAt(d, i0), this.frameAt(d, i1), pos - i0);
      const pose = f.p;
      const sw = pose ? Math.hypot(pose[11][0] - pose[12][0], pose[11][1] - pose[12][1]) || 1 : 1;
      const midZ = pose ? (pose[11][2] + pose[12][2]) / 2 : 0;
      const depth = (q: number[]) => -(q[2] - midZ) * POSE_DEPTH;  // toward the camera = +z, shoulders at 0
      this.faceMesh.visible = showFace && !!f.f;
      if (f.f && showFace) {
        const fw = Math.max(...f.f.map(p => p[0])) - Math.min(...f.f.map(p => p[0]));
        const pos = this.faceGeo.attributes['position'] as THREE.BufferAttribute;
        // nose depth from the body tracker; without it the face sits behind the hands
        const noseZ = pose ? Math.min(Math.max(depth(pose[0]), 0.15 * sw), 0.7 * sw) : -0.45 * fw, n1 = f.f[1][2] || 0;
        f.f.forEach((p, k) => pos.setXYZ(k, p[0], -p[1], noseZ - ((p[2] || 0) - n1)));
        pos.needsUpdate = true;
        this.faceGeo.computeVertexNormals();
        const F = f.f.map((_, k) => new THREE.Vector3(pos.getX(k), pos.getY(k), pos.getZ(k)));
        this.updateEyes(F, f.f.length >= 478);
        this.updateBrows(F, true);
        this.updateLashes(F, true);
      } else {
        this.updateEyes([], false);
        this.updateBrows([], false);
        this.updateLashes([], false);
      }
      for (let k = 0; k < 2; k++) {
        const h = showHands ? f.h[k] : null;
        let wz = 0;
        if (pose && h) {
          const pk = Math.hypot(pose[15][0] - h[0][0], pose[15][1] - h[0][1]) < Math.hypot(pose[16][0] - h[0][0], pose[16][1] - h[0][1]) ? 15 : 16;
          wz = Math.min(Math.max(depth(pose[pk]), -0.3 * sw), 1.6 * sw);  // a hand can't reach further than an arm
        }
        const w3 = f.w?.[k] ?? null;
        const palm3 = w3 ? Math.hypot(w3[9][0] - w3[0][0], w3[9][1] - w3[0][1], w3[9][2] - w3[0][2]) : 0;
        const sc = this.show === 'all' && this.faceH && palm3 > 1e-6 ? (PALM_PER_FACE * this.faceH) / palm3 : this.scales[k];
        try { this.updateHand(this.hands[k], h, w3, sc, wz); }
        catch { this.hands[k].g.visible = false; }
      }
    } else {
      this.hands.forEach(h => (h.g.visible = false));
      if (this.faceMesh) this.faceMesh.visible = false;
      this.updateEyes([], false);
      this.updateBrows([], false);
      this.updateLashes([], false);
    }
    if (this.show === 'hands' && d) this.follow();
    this.controls?.update();
    const visible = this.hands.filter(h => h.g.visible);
    if (this.split && visible.length === 2) this.renderSplit(visible);
    else this.renderer.render(this.scene, this.camera);
  }

  /** Two hands far apart: left half follows the hand on the left, right half the other.
   * Both halves use the main view's angle and zoom, so dragging turns both. */
  private renderSplit(visible: Hand[]): void {
    const r = this.renderer!, c = this.canvasRef.nativeElement, W = c.clientWidth, H = c.clientHeight;
    const centre = (h: Hand) => h.pts.reduce((v, p) => v.add(p), new THREE.Vector3()).multiplyScalar(1 / Math.max(1, h.pts.length));
    const sides = visible.map(centre).sort((a, b) => a.x - b.x);
    const offset = this.camera.position.clone().sub(this.controls!.target);
    r.setScissorTest(true);
    for (let k = 0; k < 2; k++) {
      this.sideAt[k] = this.sideAt[k] ? this.sideAt[k]!.lerp(sides[k], 0.2) : sides[k].clone();
      this.sideCam.fov = this.camera.fov; this.sideCam.aspect = (W / 2) / H;
      this.sideCam.near = this.camera.near; this.sideCam.far = this.camera.far;
      this.sideCam.position.copy(this.sideAt[k]!).add(offset);
      this.sideCam.lookAt(this.sideAt[k]!);
      this.sideCam.updateProjectionMatrix();
      r.setViewport(k * W / 2, 0, W / 2, H);
      r.setScissor(k * W / 2, 0, W / 2, H);
      r.render(this.scene, this.sideCam);
    }
    r.setScissorTest(false);
    r.setViewport(0, 0, W, H);
  }

  /** Hands close-up: ease the view's centre toward the visible hands. */
  private follow(): void {
    const pts = this.hands.filter(h => h.g.visible).flatMap(h => h.pts);
    if (!pts.length || !this.controls) return;
    const c = pts.reduce((v, p) => v.add(p), new THREE.Vector3()).multiplyScalar(1 / pts.length);
    if (!this.followAt) {
      this.followAt = c.clone();
      this.resetView();
      return;
    }
    const step = c.clone().sub(this.followAt).multiplyScalar(0.3);
    this.followAt.add(step);
    this.camera.position.add(step);
    this.controls.target.add(step);
  }

  private updateHand(H: Hand, img: number[][] | null, world: number[][] | null, scale: number, wristZ = 0): void {
    if (!img || !world) { H.g.visible = false; return; }
    H.g.visible = true;
    const w0 = world[0], i0 = img[0];
    let P = world.map(p => new THREE.Vector3(i0[0] + (p[0] - w0[0]) * scale, -(i0[1] + (p[1] - w0[1]) * scale), wristZ - (p[2] - w0[2]) * scale));
    // hand reference length (wrist -> middle knuckle); gate out a hand that isn't
    // really tracked rather than draw a broken shape.
    const handRef = P[9].distanceTo(P[0]);
    if (!(handRef > 1e-3) || !Number.isFinite(handRef)) { H.g.visible = false; return; }
    // anatomical constraint: clamp bone lengths so no finger can stretch or balloon
    // (noisy tracking, the learner's own uncontrolled capture especially).
    // finger thickness from this hand's own size (wrist -> middle knuckle is ~PALM_MM)
    const r = FINGER_MM * handRef / PALM_MM;
    // guard rails: fingers in a real hand's length order, and never through the palm
    P = noPassThrough(guardRails(P), r);
    H.pts = P;
    // palm normal (dorsal side faces away from the palm) -- used for nail placement and the palm hull
    const n = new THREE.Vector3().subVectors(P[5], P[0]).cross(new THREE.Vector3().subVectors(P[17], P[0])).normalize();
    const unit = (a: THREE.Vector3, b: THREE.Vector3) => new THREE.Vector3().subVectors(a, b).normalize();
    FINGERS.forEach((fg, k) => {
      // start a little inside the palm so finger and palm read as one piece
      const thumb = fg.chain[0] === 1;
      let pts = fg.chain.map(j => P[j].clone()), radii = fg.r.map(x => x * r);
      if (thumb) {
        // fixed thumb: the visible thumb starts near its knuckle; its base bone is wrapped into the palm (thumb pad)
        pts = [P[1].clone().lerp(P[2], 0.3), P[2].clone(), P[3].clone(), P[4].clone()];
        radii = [radii[0] * 1.22, radii[1] * 1.05, radii[2], radii[3]];
      } else pts[0].lerp(P[0], 0.12);
      H.fingers[k].geometry.dispose();
      H.fingers[k].geometry = fingerDetailed(pts, radii, false);   // blended finger (no knuckle bump: it poked through the slimmer palm)
      H.tips[k].visible = false;                                               // tip is part of the finger geometry now
      // fingernail on the last phalanx's dorsal side (derived from how the finger bends)
      const [a0, b0, cj, d0] = fg.chain, tip = P[d0], prev = P[cj];
      const palmar = new THREE.Vector3()
        .add(unit(P[0], P[a0])).add(unit(P[b0], P[a0])).add(unit(P[a0], P[b0]))
        .add(unit(P[cj], P[b0])).add(unit(P[b0], P[cj])).add(unit(P[d0], P[cj]));
      let dn = palmar.lengthSq() > 0.05 ? palmar.normalize().negate() : n.clone();
      const u = unit(tip, prev); dn.addScaledVector(u, -dn.dot(u)).normalize();
      const w = new THREE.Vector3().crossVectors(dn, u).normalize();
      H.nails[k].geometry.dispose();
      H.nails[k].geometry = nailPlate(prev, tip, dn, w, fg.r[3] * r);
    });
    H.palm.geometry.dispose();
    H.palm.geometry = hullPalm(P, r, thumbPadSeeds(P, r * 0.88));
  }
}
