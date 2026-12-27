import { Component, OnDestroy, computed, inject, signal } from '@angular/core';
import { NavigationEnd, Router } from '@angular/router';
import { filter } from 'rxjs';
import { StudyService } from '../../../core/services/study.service';

/** On Learn / Stories during Phase 3 and 4: where the participant is in the study, and the way
 * on (next sign, back to the Study page). Tries are counted from the coach's saved attempts. */
@Component({
  selector: 'app-study-bar',
  standalone: true,
  template: `
    @if (visible()) {
      <div class="shrink-0 z-20 px-4 sm:px-6 md:px-8 py-2.5 bg-accent text-white flex flex-wrap items-center gap-x-4 gap-y-2 text-sm shadow-sm">
        <span class="font-semibold">{{ step()!.title }}</span>
        @if (step()!.app === 'learn') {
          <span>{{ (sign() || "").toUpperCase() }} · sign {{ signIndex() + 1 }} of {{ signs().length }} · try {{ Math.min(triesOf(sign()) + 1, tries()) }} of {{ tries() }}</span>
          <span class="flex gap-1">@for (t of range(tries()); track t) { <span class="w-2 h-2 rounded-full" [class]="t <= triesOf(sign()) ? 'bg-white' : 'bg-white/30'"></span> }</span>
          <span class="flex-1"></span>
          @if (allDone()) {
            <button (click)="back()" class="h-8 px-3 rounded-lg bg-white text-accent font-medium">All signs done → questions</button>
          } @else if (triesOf(sign()) >= tries()) {
            <button (click)="next()" class="h-8 px-3 rounded-lg bg-white text-accent font-medium">Next sign: {{ nextSign()?.toUpperCase() }} →</button>
          }
          <button (click)="back()" class="h-8 px-3 rounded-lg border border-white/50 text-white/90 hover:text-white">Study page</button>
        } @else {
          <span>Watch the avatar sign your story, then sign it yourself.</span>
          <span class="flex-1"></span>
          <button (click)="storyDone()" [disabled]="busy" class="h-8 px-3 rounded-lg bg-white text-accent font-medium">I'm done → questions</button>
          <button (click)="back()" class="h-8 px-3 rounded-lg border border-white/50 text-white/90 hover:text-white">Study page</button>
        }
      </div>
    }
  `,
})
export class StudyBarComponent implements OnDestroy {
  private study = inject(StudyService);
  private router = inject(Router);
  Math = Math;
  busy = false;
  private url = signal(this.router.url);
  private poll?: ReturnType<typeof setInterval>;
  private sub = this.router.events.pipe(filter((e): e is NavigationEnd => e instanceof NavigationEnd)).subscribe(e => { this.url.set(e.urlAfterRedirects); this.sync(); });

  step = computed(() => { const s = this.study.current(); return this.study.inProgress() && s?.kind === 'app' ? s : null; });
  visible = computed(() => {
    const s = this.step(), path = this.url().split('?')[0];
    return !!s && ((s.app === 'learn' && path === '/learn') || (s.app === 'story' && path === '/practice'));
  });
  signs = computed(() => this.step()?.signs ?? []);
  tries = computed(() => this.step()?.tries ?? 3);
  sign = computed(() => new URLSearchParams(this.url().split('?')[1] ?? '').get('sign') ?? this.signs()[0]);
  signIndex = computed(() => Math.max(0, this.signs().indexOf(this.sign() ?? '')));

  constructor() { this.study.refresh(); this.sync(); }
  ngOnDestroy(): void { this.sub.unsubscribe(); clearInterval(this.poll); }

  range(n: number): number[] { return Array.from({ length: n }, (_, i) => i + 1); }
  triesOf(w: string | undefined): number { return w ? this.study.state()?.tries?.[w] ?? 0 : 0; }
  nextSign(): string | undefined {
    const ss = this.signs(), i = this.signIndex();
    return [...ss.slice(i + 1), ...ss.slice(0, i)].find(w => this.triesOf(w) < this.tries());
  }
  allDone(): boolean { return this.signs().every(w => this.triesOf(w) >= this.tries()); }

  next(): void { this.router.navigate(['/learn'], { queryParams: { sign: this.nextSign() } }); }
  back(): void { this.router.navigateByUrl('/study'); }
  storyDone(): void {
    const s = this.step(); if (!s) return;
    this.busy = true;
    this.study.submit(s.id, { done_at: new Date().toISOString() }).subscribe({ next: () => { this.busy = false; this.back(); }, error: () => this.busy = false });
  }

  /** While the bar shows on Learn, re-count tries every few seconds (each coached try is saved). */
  private sync(): void {
    clearInterval(this.poll); this.poll = undefined;
    const path = this.url().split('?')[0];
    if (path === '/learn' || path === '/practice') this.study.refresh();
    if (path === '/learn') this.poll = setInterval(() => { if (this.visible()) this.study.refresh(); }, 4000);
  }
}
