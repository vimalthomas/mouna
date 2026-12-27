import { AfterViewInit, Component, ElementRef, Input, OnChanges, OnDestroy, ViewChild } from '@angular/core';
import { environment } from '../../../../environments/environment';
import { CriticalPoint, SkinData } from '../../../core/models/sign.model';

type Pt = number[];
type Frame = { h: (Pt[] | null)[]; p?: Pt[] | null };

const HAND = [[0, 1], [1, 2], [2, 3], [3, 4], [0, 5], [5, 6], [6, 7], [7, 8], [5, 9], [9, 10], [10, 11], [11, 12], [9, 13], [13, 14], [14, 15], [15, 16], [13, 17], [17, 18], [18, 19], [19, 20], [0, 17]];
const BODY = [[11, 12], [11, 13], [13, 15], [12, 14], [14, 16], [9, 10]];
const YOU = '#f2a541', EX = '#3cc2a8', KEY = '#ff5d73';
const mid = (a: Pt, b: Pt): Pt => [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
const dist = (a: Pt, b: Pt) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** Face / body places from a frame's upper-body pose (image px), as the critical-point checks use them. */
function places(p?: Pt[] | null): Record<string, Pt> & { sw: number } | null {
  if (!p || p.length < 13) return null;
  const nose = p[0], eyes = mid(p[2], p[5]), mouth = mid(p[9], p[10]), sh = mid(p[11], p[12]), sw = dist(p[11], p[12]) || 1;
  return { nose, eyes, mouth, lips: mouth, chin: [mouth[0] + (mouth[0] - nose[0]) * 0.9, mouth[1] + (mouth[1] - nose[1]) * 0.9],
    forehead: [eyes[0] + (eyes[0] - mouth[0]) * 0.8, eyes[1] + (eyes[1] - mouth[1]) * 0.8], chest: [sh[0], sh[1] + 0.35 * sw], sh, sw } as never;
}

/**
 * Show and tell: the learner's try and the example frozen on the same critical moment, side by side --
 * your bones orange, the example's green, the joints that matter ringed, an arrow from where your hand is to
 * where it should be, a ghost of a missing hand, and the instruction. (Chosen in lab showtell, 2026-12-27.)
 */
@Component({
  selector: 'app-show-tell',
  standalone: true,
  template: `
    @if (exampleOnly) {
      <!-- Get set: the example alone, frozen on this key point, as a reminder before the try -->
      <figure class="m-0">
        <canvas #ex class="w-full rounded-lg bg-[#15141b]" style="aspect-ratio:4/3"></canvas>
        <figcaption class="text-[13px] text-ink mt-1.5 leading-snug">{{ point?.say }}@if (point && !point.reliable) { <span class="text-ink-faint"> (worth a look)</span> }</figcaption>
      </figure>
    } @else {
    <div class="rounded-xl border border-border/60 bg-surface-sunk/40 p-3 mt-3">
      <p class="text-[15px] text-ink"><b>{{ point?.say }}</b>@if (moveWords) { <span class="text-ink-muted"> Move it {{ moveWords }}.</span> }</p>
      <div class="grid grid-cols-2 gap-2 mt-2">
        <figure class="m-0">
          <canvas #you class="w-full rounded-lg bg-[#15141b]" style="aspect-ratio:4/3"></canvas>
          <figcaption class="text-[11px] text-ink-muted mt-1"><span class="inline-block w-2.5 h-2.5 rounded-sm align-middle mr-1" style="background:#f2a541"></span>You{{ point?.met === false ? ' · not there yet' : point?.met ? ' · right' : '' }}</figcaption>
        </figure>
        <figure class="m-0">
          <canvas #ex class="w-full rounded-lg bg-[#15141b]" style="aspect-ratio:4/3"></canvas>
          <figcaption class="text-[11px] text-ink-muted mt-1"><span class="inline-block w-2.5 h-2.5 rounded-sm align-middle mr-1" style="background:#3cc2a8"></span>The example · how it should look</figcaption>
        </figure>
      </div>
      <p class="text-[11px] text-ink-faint mt-1.5"><span style="color:#ff5d73">○</span> what matters · <span class="text-ink-muted">◌ arrow</span> where it should be</p>
    </div>
    }
    <video #youVid [src]="attemptVideoUrl || ''" muted playsinline preload="auto" class="hidden" (loadeddata)="seek()" (seeked)="draw()"></video>
    <video #exVid [src]="exampleVideoUrl || ''" muted playsinline preload="auto" class="hidden" (loadeddata)="seek()" (seeked)="draw()"></video>
  `,
})
export class ShowTellComponent implements AfterViewInit, OnChanges, OnDestroy {
  @Input() point: CriticalPoint | null = null;
  @Input() attemptSkin: SkinData | null = null;
  @Input() attemptVideoUrl: string | null = null;
  @Input() word = '';
  @Input() exampleVideoUrl: string | null = null;
  /** Get set: only the example's frozen moment and the instruction (no try yet). */
  @Input() exampleOnly = false;
  @ViewChild('you') youCanvas?: ElementRef<HTMLCanvasElement>;
  @ViewChild('ex') exCanvas!: ElementRef<HTMLCanvasElement>;
  @ViewChild('youVid') youVid?: ElementRef<HTMLVideoElement>;
  @ViewChild('exVid') exVid?: ElementRef<HTMLVideoElement>;
  private exSkin: SkinData | null = null;
  private loadedWord = '';
  private ready = false;

  get moveWords(): string { return this.point?.met === false && this.point?.toward?.length ? this.point.toward.join(' and ') : ''; }

  ngAfterViewInit(): void { this.ready = true; this.load(); }
  ngOnChanges(): void { if (this.ready) this.load(); }
  ngOnDestroy(): void { this.ready = false; }

  private async load(): Promise<void> {
    if (this.word && this.word !== this.loadedWord) {
      this.loadedWord = this.word;
      try {
        const r = await fetch(`${environment.apiBaseUrl}/signs/${encodeURIComponent(this.word)}/skin`);
        this.exSkin = r.ok ? await r.json() : null;
      } catch { this.exSkin = null; }
    }
    this.seek(); this.draw();
  }

  seek(): void {
    const y = this.youVid?.nativeElement, e = this.exVid?.nativeElement, p = this.point;
    if (!p) return;
    // the try is captured at 10 fps; the example time comes from its own tracking
    if (y && y.readyState >= 1 && p.moment != null) y.currentTime = Math.min(p.moment / 10, Math.max(0, (y.duration || 99) - 0.05));
    if (e && e.readyState >= 1 && p.example_s != null) e.currentTime = Math.min(p.example_s, Math.max(0, (e.duration || 99) - 0.05));
  }

  /** what to ring and where the arrow goes for this point on one frame (image px) */
  private explain(f: Frame | undefined, met: boolean | null | undefined) {
    const out: { joints: Pt[]; arrow: [Pt, Pt] | null; target: Pt | null } = { joints: [], arrow: null, target: null };
    const pl = places(f?.p), hands = (f?.h ?? []).filter(Boolean) as Pt[][], k = this.point?.kind;
    if (!f || !pl) return out;
    if (k === 'near') {
      const target = pl[(this.point?.params?.['place'] as string) ?? 'mouth'];
      let best: { d: number; q: Pt } | null = null;
      for (const h of hands) for (const q of h) { const d = dist(q, target); if (!best || d < best.d) best = { d, q }; }
      out.target = target;
      if (best) { out.joints = [best.q]; if (met === false) out.arrow = [best.q, target]; }
    } else if (k === 'contact' && hands.length === 2) {
      let best: { d: number; a: Pt; b: Pt } | null = null;
      for (const a of hands[0]) for (const b of hands[1]) { const d = dist(a, b); if (!best || d < best.d) best = { d, a, b }; }
      out.joints = [best!.a, best!.b]; if (met === false) out.arrow = [best!.a, best!.b];
    } else if (k === 'cross' || k === 'two_hands') {
      out.joints = hands.map(h => h[0]);
    } else if (k === 'handshape' && hands.length) {
      out.joints = hands[0].filter((_, i) => [4, 8, 12, 16, 20].includes(i));
    }
    return out;
  }

  draw(): void {
    if (!this.ready || !this.point) return;
    const p = this.point;
    // --- you: your recording (mirrored, as you saw yourself) + your bones ---
    if (this.youCanvas) {
      const ys = this.attemptSkin, yi = Math.max(0, Math.min((ys?.frames.length ?? 1) - 1, p.moment ?? 0));
      const fy = ys?.frames[yi] as unknown as Frame | undefined;
      this.paint(this.youCanvas.nativeElement, this.youVid?.nativeElement, ys, fy, YOU, !!ys?.mirrored, this.explain(fy, p.met));
      // a missing hand: the example's other hand as a dashed ghost on YOUR body
      if (p.kind === 'two_hands' && p.met === false && this.exSkin && fy) this.ghost(fy, ys!);
    }
    // --- the example ---
    const es = this.exSkin, ei = es ? Math.max(0, Math.min(es.frames.length - 1, Math.round((p.example_s ?? 0) * es.fps))) : 0;
    const fe = es?.frames[ei] as unknown as Frame | undefined;
    this.paint(this.exCanvas.nativeElement, this.exVid?.nativeElement, es, fe, EX, false, this.explain(fe, true));
  }

  private crop(d: SkinData | null | undefined) {
    const sws: number[] = [], xs: number[] = [], ys: number[] = [];
    for (const f of d?.frames ?? []) { const pl = places((f as unknown as Frame).p); if (pl) { sws.push(pl.sw); xs.push(pl['sh'][0]); ys.push(pl['sh'][1]); } }
    const med = (a: number[]) => a.sort((x, y) => x - y)[Math.floor(a.length / 2)];
    const W = d?.width ?? 640, H = d?.height ?? 480, s = sws.length ? med(sws) : W / 3;
    const x = xs.length ? med(xs) : W / 2, y = ys.length ? med(ys) : H / 2, w = s * 3.2, h = w * 0.75;
    return { x: x - w / 2, y: y - h * 0.62, w, h };
  }

  private paint(cv: HTMLCanvasElement, vid: HTMLVideoElement | undefined, d: SkinData | null | undefined, f: Frame | undefined,
                color: string, mirrored: boolean, ex: ReturnType<ShowTellComponent['explain']>): void {
    const W = 640, H = 480; cv.width = W; cv.height = H;
    const c = cv.getContext('2d')!; c.fillStyle = '#15141b'; c.fillRect(0, 0, W, H);
    if (!d) return;
    const cr = this.crop(d), map = (q: Pt): Pt => [(q[0] - cr.x) / cr.w * W, (q[1] - cr.y) / cr.h * H];
    if (vid && vid.readyState >= 2) {
      try {
        c.save();
        if (mirrored) { c.translate(W, 0); c.scale(-1, 1); c.drawImage(vid, d.width - cr.x - cr.w, cr.y, cr.w, cr.h, 0, 0, W, H); }
        else c.drawImage(vid, cr.x, cr.y, cr.w, cr.h, 0, 0, W, H);
        c.restore();
        c.fillStyle = 'rgba(0,0,0,0.35)'; c.fillRect(0, 0, W, H);
      } catch { c.restore(); }
    }
    if (!f) return;
    c.strokeStyle = color; c.fillStyle = color; c.lineWidth = 3; c.lineCap = 'round';
    const line = (a: Pt, b: Pt) => { const x = map(a), y = map(b); c.beginPath(); c.moveTo(x[0], x[1]); c.lineTo(y[0], y[1]); c.stroke(); };
    if (f.p) for (const [a, b] of BODY) if (f.p[a] && f.p[b]) line(f.p[a], f.p[b]);
    for (const h of f.h) { if (!h) continue; for (const [a, b] of HAND) line(h[a], h[b]); for (const q of h) { const x = map(q); c.beginPath(); c.arc(x[0], x[1], 2.8, 0, 7); c.fill(); } }
    for (const j of ex.joints) this.ring(c, map(j), 11, KEY, false);
    if (ex.target) this.ring(c, map(ex.target), 16, '#ffffff', true);
    if (ex.arrow) this.arrow(c, map(ex.arrow[0]), map(ex.arrow[1]));
  }

  private ghost(fy: Frame, ys: SkinData): void {
    const es = this.exSkin!, p = this.point!, ei = Math.max(0, Math.min(es.frames.length - 1, Math.round((p.example_s ?? 0) * es.fps)));
    const fe = es.frames[ei] as unknown as Frame, pe = places(fe.p), py = places(fy.p), mine = fy.h.find(Boolean);
    if (!pe || !py) return;
    const toYou = (q: Pt): Pt => [py['sh'][0] - (q[0] - pe['sh'][0]) / pe.sw * py.sw, py['sh'][1] + (q[1] - pe['sh'][1]) / pe.sw * py.sw];
    const cand = (fe.h.filter(Boolean) as Pt[][]).map(h => h.map(toYou));
    const g = mine ? cand.sort((A, B) => dist(B[0], mine[0]) - dist(A[0], mine[0]))[0] : cand[0];
    if (!g) return;
    const cv = this.youCanvas!.nativeElement, c = cv.getContext('2d')!, cr = this.crop(ys), map = (q: Pt): Pt => [(q[0] - cr.x) / cr.w * 640, (q[1] - cr.y) / cr.h * 480];
    c.setLineDash([6, 6]); c.strokeStyle = '#ffffff'; c.lineWidth = 2.5;
    for (const [a, b] of HAND) { const x = map(g[a]), y = map(g[b]); c.beginPath(); c.moveTo(x[0], x[1]); c.lineTo(y[0], y[1]); c.stroke(); }
    c.setLineDash([]); const w = map(g[0]); c.fillStyle = '#ffffff'; c.font = '600 15px -apple-system, sans-serif'; c.fillText('your other hand goes here', w[0] - 80, w[1] + 28);
  }

  private ring(c: CanvasRenderingContext2D, q: Pt, r: number, color: string, dash: boolean): void {
    c.strokeStyle = color; c.lineWidth = 3; c.setLineDash(dash ? [6, 5] : []); c.beginPath(); c.arc(q[0], q[1], r, 0, 7); c.stroke(); c.setLineDash([]);
  }
  private arrow(c: CanvasRenderingContext2D, a: Pt, b: Pt): void {
    const ang = Math.atan2(b[1] - a[1], b[0] - a[0]);
    if (Math.hypot(b[0] - a[0], b[1] - a[1]) < 4) return;
    c.strokeStyle = '#ffffff'; c.fillStyle = '#ffffff'; c.lineWidth = 4;
    c.beginPath(); c.moveTo(a[0], a[1]); c.lineTo(b[0] - Math.cos(ang) * 12, b[1] - Math.sin(ang) * 12); c.stroke();
    c.beginPath(); c.moveTo(b[0], b[1]); c.lineTo(b[0] - Math.cos(ang - 0.45) * 18, b[1] - Math.sin(ang - 0.45) * 18); c.lineTo(b[0] - Math.cos(ang + 0.45) * 18, b[1] - Math.sin(ang + 0.45) * 18); c.closePath(); c.fill();
  }
}
