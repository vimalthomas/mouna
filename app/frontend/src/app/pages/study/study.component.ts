import { Component, OnDestroy, OnInit, computed, effect, inject } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { NgTemplateOutlet } from '@angular/common';
import { Router } from '@angular/router';
import { AuthService } from '../../core/services/auth.service';
import { SignsApiService } from '../../core/services/signs-api.service';
import { StudyService, StudyStep, StudyStory } from '../../core/services/study.service';
import { environment } from '../../../environments/environment';

/** The participant's study, one step at a time (steps: data/references/study_protocol.json).
 * Overview, consent, screener and questions happen here; Phase 3 and 4 open the real
 * Learn and Stories pages with the study bar on top, then come back here. */
@Component({
  selector: 'app-study',
  standalone: true,
  imports: [FormsModule, NgTemplateOutlet],
  template: `
    <ng-template #doc let-body>
      @for (p of body; track $index) {
        @if (p.startsWith('## ')) { <h2 class="font-display text-2xl text-ink mt-1 mb-3">{{ p.slice(3) }}</h2> }
        @else if (p.startsWith('### ')) { <h3 class="text-sm font-semibold uppercase tracking-wide text-teal mt-5 mb-2">{{ p.slice(4) }}</h3> }
        @else if (p.startsWith('- ')) { <p class="text-ink leading-relaxed pl-5 -indent-3 mb-1">•&nbsp; {{ p.slice(2) }}</p> }
        @else {
          <p class="text-ink leading-relaxed mb-3 whitespace-pre-line">@for (part of bold(p); track $index) { @if (part.b) { <strong>{{ part.t }}</strong> } @else { {{ part.t }} } }</p>
        }
      }
    </ng-template>
    <div class="max-w-6xl mx-auto pt-2">
      @if (ended) {
        <!-- not eligible / declined: thank them, then sign out -->
        <div class="max-w-xl mx-auto mt-10 rounded-2xl border border-border/60 bg-surface p-8 text-center">
          <h1 class="font-display text-3xl text-ink">Thank you</h1>
          @for (p of ended; track $index) { <p class="text-ink-muted mt-3">{{ p }}</p> }
          <p class="text-xs text-ink-faint mt-6">Signing you out in {{ countdown }} s…</p>
          <button (click)="signOut()" class="mt-3 h-10 px-5 rounded-xl bg-accent text-white text-sm font-medium">OK</button>
        </div>
      } @else if (!study.state()) {
        <p class="text-ink-muted mt-6">{{ loadError || 'Loading your study…' }}</p>
      } @else {
        <div class="flex flex-col lg:flex-row gap-6">
          <!-- where they are -->
          <aside class="lg:w-64 shrink-0">
            <p class="text-[11px] font-semibold uppercase tracking-wider text-ink-faint">Study · {{ study.state()!.participant }}</p>
            <ol class="mt-3 space-y-0.5 hidden lg:block">
              @for (s of steps(); track s.id; let i = $index) {
                <li class="flex items-center gap-2.5 px-2 py-1.5 rounded-lg text-sm"
                  [class]="s.id === step()?.id ? 'bg-accent/10 text-ink font-medium' : i < index() ? 'text-ink-muted' : 'text-ink-faint'">
                  <span class="w-5 h-5 rounded-full shrink-0 flex items-center justify-center text-[10px] border"
                    [class]="i < index() ? 'bg-teal border-teal text-white' : s.id === step()?.id ? 'border-accent text-accent' : 'border-border'">{{ i < index() ? '✓' : i + 1 }}</span>
                  {{ s.title }}
                </li>
              }
            </ol>
            <p class="lg:hidden text-sm text-ink-muted mt-1">Step {{ index() + 1 }} of {{ steps().length }}</p>
          </aside>

          @if (step(); as s) {
            <section class="flex-1 min-w-0 max-w-3xl">
              <h1 class="font-display text-3xl sm:text-4xl text-ink">{{ s.title }}</h1>
              @if (s.intro) { <p class="text-ink-muted mt-2">{{ s.intro }}</p> }

              <div class="mt-6 rounded-2xl border border-border/60 bg-surface p-5 sm:p-7">
                @switch (s.kind) {
                  @case ('text') {
                    <ng-container *ngTemplateOutlet="doc; context: { $implicit: s.body }" />
                    <button (click)="send({})" [disabled]="busy" class="mt-4 h-11 px-6 rounded-xl bg-accent text-white font-medium disabled:opacity-50">{{ s.button || 'Continue' }}</button>
                  }

                  @case ('consent') {
                    <div class="max-h-[55vh] overflow-y-auto pr-2 border-b border-border/50 pb-4">
                      <ng-container *ngTemplateOutlet="doc; context: { $implicit: s.body }" />
                    </div>
                    <div class="mt-5 space-y-3">
                      @for (a of s.agree; track a.key) {
                        <label class="flex items-start gap-3 cursor-pointer text-ink">
                          <input type="checkbox" class="mt-1 w-4 h-4" [(ngModel)]="draft[a.key]" /> <span>{{ a.text }}</span>
                        </label>
                      }
                    </div>
                    <div class="mt-6 flex flex-wrap items-center gap-3">
                      <button (click)="send(consentAnswers())" [disabled]="busy || !allAgreed()" class="h-11 px-6 rounded-xl bg-accent text-white font-medium disabled:opacity-40">I agree, continue</button>
                      <button (click)="decline()" [disabled]="busy" class="h-11 px-4 rounded-xl border border-border/70 text-ink-muted hover:text-ink text-sm">{{ s.decline || 'I do not agree' }}</button>
                    </div>
                  }

                  @case ('form') {
                    @for (q of s.questions; track q.key; let i = $index) {
                      @if (q.group && q.group !== s.questions![i - 1]?.group) { <h3 class="text-sm font-semibold text-teal mt-6 mb-1">{{ q.group }}</h3> }
                      <div class="py-4 border-b border-border/40 last:border-0">
                        <p class="text-ink">{{ q.text }}</p>
                        @if (q.type === 'choice') {
                          <div class="mt-2 flex flex-col gap-1.5">
                            @for (o of q.options; track o) {
                              <label class="flex items-center gap-2.5 px-3 py-2 rounded-lg border cursor-pointer text-sm"
                                [class]="draft[q.key] === o ? 'border-accent bg-accent/5 text-ink' : 'border-border/60 text-ink-muted hover:text-ink'">
                                <input type="radio" [name]="q.key" [value]="o" [(ngModel)]="draft[q.key]" /> {{ o }}
                              </label>
                            }
                          </div>
                        } @else if (q.type === 'likert') {
                          <div class="mt-2 flex flex-wrap items-center gap-1.5">
                            <span class="text-[11px] text-ink-faint w-full sm:w-auto sm:mr-1">{{ q.low }}</span>
                            @for (n of range(q.scale || 7); track n) {
                              <button type="button" (click)="draft[q.key] = n" [attr.aria-pressed]="draft[q.key] === n"
                                class="w-10 h-10 rounded-lg border text-sm"
                                [class]="draft[q.key] === n ? 'bg-accent border-accent text-white' : 'border-border/70 text-ink hover:border-accent/60'">{{ n }}</button>
                            }
                            <span class="text-[11px] text-ink-faint sm:ml-1">{{ q.high }}</span>
                            @if (q.na) {
                              <button type="button" (click)="draft[q.key] = 'NA'" class="ml-2 h-10 px-3 rounded-lg border text-xs"
                                [class]="draft[q.key] === 'NA' ? 'bg-ink border-ink text-background' : 'border-border/70 text-ink-muted'">N/A</button>
                            }
                          </div>
                        } @else {
                          <textarea [(ngModel)]="draft[q.key]" rows="3" class="mt-2 w-full rounded-lg border border-border/70 bg-background p-3 text-sm text-ink focus:outline-none focus:border-accent/60"></textarea>
                        }
                      </div>
                    }
                    @if (error) { <p class="text-sm text-red-600 mt-3">{{ error }}</p> }
                    <button (click)="sendForm(s)" [disabled]="busy" class="mt-5 h-11 px-6 rounded-xl bg-accent text-white font-medium disabled:opacity-50">Continue</button>
                    <span class="ml-3 text-xs text-ink-faint">{{ unanswered(s) ? unanswered(s) + ' left to answer' : 'All answered' }}</span>
                  }

                  @case ('signs') {
                    @if (taskIndex < (s.signs?.length || 0)) {
                      <div class="flex items-baseline justify-between gap-3">
                        <h2 class="font-display text-3xl text-ink uppercase">{{ s.signs![taskIndex] }}</h2>
                        <span class="text-sm text-ink-muted">Sign {{ taskIndex + 1 }} of {{ s.signs!.length }}</span>
                      </div>
                      <div class="mt-4 bg-black rounded-xl aspect-video flex items-center justify-center overflow-hidden">
                        @if (videoUrl) {
                          @if (s.video === 'once') {
                            <video [src]="videoUrl" autoplay muted playsinline (ended)="watched = true" class="w-full h-full object-contain"></video>
                          } @else {
                            <video [src]="videoUrl" autoplay loop muted playsinline controls [playbackRate]="slow ? 0.5 : 1" (playing)="watched = true" class="w-full h-full object-contain"></video>
                          }
                        } @else { <div class="w-7 h-7 border-2 border-white/30 border-t-white rounded-full animate-spin"></div> }
                      </div>
                      @if (s.video !== 'once') {
                        <label class="mt-2 inline-flex items-center gap-2 text-sm text-ink-muted cursor-pointer"><input type="checkbox" [(ngModel)]="slow" /> Slow motion</label>
                      }
                      <div class="mt-5 flex flex-wrap items-center gap-3">
                        @if (triesDone < (s.tries || 1)) {
                          <button (click)="didTry(s)" [disabled]="s.video === 'once' && !watched" class="h-11 px-6 rounded-xl bg-accent text-white font-medium disabled:opacity-40">
                            {{ (s.tries || 1) > 1 ? 'I signed it (try ' + (triesDone + 1) + ' of ' + s.tries + ')' : 'I signed it' }}</button>
                          @if (s.video === 'once' && !watched) { <span class="text-xs text-ink-faint">Watch the sign first.</span> }
                        }
                        @for (t of range(s.tries || 1); track t) {
                          @if ((s.tries || 1) > 1) { <span class="w-2.5 h-2.5 rounded-full" [class]="t <= triesDone ? 'bg-teal' : 'bg-border'"></span> }
                        }
                      </div>
                    } @else {
                      <p class="text-ink">All {{ s.signs?.length }} signs done.</p>
                      <button (click)="send({ tries: log })" [disabled]="busy" class="mt-4 h-11 px-6 rounded-xl bg-accent text-white font-medium disabled:opacity-50">Continue</button>
                    }
                  }

                  @case ('story') {
                    <p class="text-[11px] font-semibold uppercase tracking-wider text-ink-faint">{{ s.story?.title }}</p>
                    @for (x of s.story?.sentences; track $index) {
                      <div class="mt-4">
                        <p class="font-display text-2xl text-ink">{{ x.english }}</p>
                        <p class="mt-1 text-lg tracking-wide text-teal font-semibold">{{ x.gloss.join(' ') }}</p>
                      </div>
                    }
                    <button (click)="send({ signed_at: now() })" [disabled]="busy" class="mt-6 h-11 px-6 rounded-xl bg-accent text-white font-medium disabled:opacity-50">I signed the story</button>
                  }

                  @case ('app') {
                    @if (s.app === 'learn') {
                      <div class="divide-y divide-border/40">
                        @for (w of s.signs; track w) {
                          <div class="flex items-center gap-4 py-3">
                            <span class="w-24 font-semibold uppercase text-ink">{{ w }}</span>
                            <span class="flex gap-1.5">@for (t of range(s.tries || 3); track t) { <span class="w-2.5 h-2.5 rounded-full" [class]="t <= triesOf(w) ? 'bg-teal' : 'bg-border'"></span> }</span>
                            <span class="text-xs text-ink-faint">{{ triesOf(w) }} of {{ s.tries }} tries</span>
                          </div>
                        }
                      </div>
                      @if (appDone(s)) {
                        <button (click)="send({ tries: study.state()!.tries })" [disabled]="busy" class="mt-5 h-11 px-6 rounded-xl bg-accent text-white font-medium disabled:opacity-50">Continue to the questions</button>
                      } @else {
                        <button (click)="openLearn(s)" class="mt-5 h-11 px-6 rounded-xl bg-accent text-white font-medium">{{ anyTries(s) ? 'Continue with ' : 'Start with ' }}{{ nextSign(s)?.toUpperCase() }}</button>
                      }
                    } @else {
                      <p class="text-ink">Your story: <strong>{{ s.story?.title }}</strong></p>
                      <div class="mt-5 flex flex-wrap gap-3">
                        <button (click)="openStory()" class="h-11 px-6 rounded-xl bg-accent text-white font-medium">Open the story</button>
                        <button (click)="send({ done_at: now() })" [disabled]="busy" class="h-11 px-5 rounded-xl border border-border/70 text-ink text-sm">I've finished the story</button>
                      </div>
                    }
                  }

                  @case ('recall') {
                    @if (taskIndex < (s.signs?.length || 0)) {
                      <p class="text-sm text-ink-muted">Sign this from memory ({{ taskIndex + 1 }} of {{ s.signs!.length }}):</p>
                      <p class="font-display text-5xl text-ink mt-4 mb-8">"{{ s.signs![taskIndex] }}"</p>
                      <button (click)="recallNext(s)" class="h-11 px-6 rounded-xl bg-accent text-white font-medium">I signed it</button>
                    } @else if (taskIndex < (s.signs?.length || 0) + (s.stories?.length || 0)) {
                      <p class="text-sm text-ink-muted">Sign this story from memory ({{ taskIndex - s.signs!.length + 1 }} of {{ s.stories!.length }}):</p>
                      @for (x of storyAt(s)?.sentences; track $index) { <p class="font-display text-3xl text-ink mt-4">{{ x.english }}</p> }
                      <button (click)="recallNext(s)" class="mt-8 h-11 px-6 rounded-xl bg-accent text-white font-medium">I signed it</button>
                    } @else {
                      <p class="text-ink">All done.</p>
                      <button (click)="send({ signed: log })" [disabled]="busy" class="mt-4 h-11 px-6 rounded-xl bg-accent text-white font-medium disabled:opacity-50">Continue</button>
                    }
                  }

                  @case ('end') {
                    @for (p of s.body; track $index) { <p class="text-ink text-lg mb-2">{{ p }}</p> }
                    <button (click)="router.navigateByUrl('/')" class="mt-4 h-11 px-6 rounded-xl border border-border/70 text-ink">Go to Home</button>
                  }
                }
                @if (error && s.kind !== 'form') { <p class="text-sm text-red-600 mt-3">{{ error }}</p> }
              </div>
            </section>
          }
        </div>
      }
    </div>
  `,
})
export class StudyComponent implements OnInit, OnDestroy {
  study = inject(StudyService);
  router = inject(Router);
  private auth = inject(AuthService);
  private signsApi = inject(SignsApiService);

  steps = computed(() => this.study.state()?.steps ?? []);
  step = this.study.current;
  index = computed(() => this.steps().findIndex(s => s.id === this.step()?.id));

  draft: Record<string, unknown> = {};
  busy = false; error = ''; loadError = '';
  ended: string[] | null = null; countdown = 8;
  // sign tasks
  taskIndex = 0; triesDone = 0; watched = false; slow = false; videoUrl: string | null = null;
  log: Record<string, string[]> = {};
  private stepSeen = '';
  private timer?: ReturnType<typeof setInterval>;
  private poll?: ReturnType<typeof setInterval>;

  constructor() {
    // a new step: fresh draft, and pick up a sign task where it was left (browser closed mid-task)
    effect(() => {
      const s = this.step();
      if (!s || s.id === this.stepSeen) return;
      this.stepSeen = s.id; this.draft = {}; this.error = '';
      const saved = this.restore(s.id);
      this.taskIndex = saved?.i ?? 0; this.triesDone = saved?.t ?? 0; this.log = saved?.log ?? {};
      if (s.kind === 'signs') this.loadVideo(s);
      if (s.kind === 'app' && s.app === 'learn') this.startPoll(); else this.stopPoll();
    });
  }

  ngOnInit(): void {
    this.study.load().subscribe({ error: e => this.loadError = e?.status === 403 ? 'The study is for participants. Enter your code on the study page.' : 'Couldn’t load your study.' });
  }
  ngOnDestroy(): void { clearInterval(this.timer); this.stopPoll(); }

  /** '**x**' in the study text -> bold */
  bold(p: string): { t: string; b: boolean }[] { return p.split('**').map((t, i) => ({ t, b: i % 2 === 1 })).filter(x => x.t); }
  range(n: number): number[] { return Array.from({ length: n }, (_, i) => i + 1); }
  now(): string { return new Date().toISOString(); }

  send(answers: Record<string, unknown>): void {
    const s = this.step(); if (!s) return;
    this.busy = true; this.error = '';
    this.study.submit(s.id, answers).subscribe({
      next: st => {
        this.busy = false; this.forget(s.id);
        if (st.status === 'ineligible' || st.status === 'declined') this.endAndSignOut(st.messages[st.status]);
        window.scrollTo?.(0, 0); document.querySelector('main')?.scrollTo?.(0, 0);
      },
      error: e => { this.busy = false; this.error = e?.error?.detail || 'Couldn’t save. Check the connection and try again.'; },
    });
  }

  // consent
  allAgreed(): boolean { return (this.step()?.agree ?? []).every(a => this.draft[a.key] === true); }
  consentAnswers(): Record<string, unknown> { return Object.fromEntries((this.step()?.agree ?? []).map(a => [a.key, this.draft[a.key] === true])); }
  decline(): void {
    if (!confirm('You chose not to agree. The study will end and you will be signed out. Is that right?')) return;
    this.send(this.consentAnswers());
  }

  // questions
  unanswered(s: StudyStep): number { return (s.questions ?? []).filter(q => q.type !== 'text' && (this.draft[q.key] === undefined || this.draft[q.key] === '')).length; }
  sendForm(s: StudyStep): void {
    if (this.unanswered(s)) { this.error = 'Please answer every question (the written ones are optional).'; return; }
    this.send({ ...this.draft });
  }

  // Starting point / Study 1: watch, sign, press the button (Zoom records the signing)
  private loadVideo(s: StudyStep): void {
    this.videoUrl = null; this.watched = false;
    const w = s.signs?.[this.taskIndex]; if (!w) return;
    this.signsApi.getVideo(w).subscribe({ next: r => this.videoUrl = `${environment.apiBaseUrl}${r.video_url}`, error: () => { this.videoUrl = null; this.watched = true; } });
  }
  didTry(s: StudyStep): void {
    const w = s.signs![this.taskIndex];
    (this.log[w] ??= []).push(this.now());
    this.triesDone++;
    if (this.triesDone >= (s.tries || 1)) { this.taskIndex++; this.triesDone = 0; this.loadVideo(s); }
    this.save(s.id);
  }

  // recall: English only
  storyAt(s: StudyStep): StudyStory | undefined { return s.stories?.[this.taskIndex - (s.signs?.length ?? 0)]; }
  recallNext(s: StudyStep): void {
    const n = s.signs?.length ?? 0;
    const key = this.taskIndex < n ? s.signs![this.taskIndex] : 'story_' + (this.storyAt(s)?.title ?? this.taskIndex);
    (this.log[key] ??= []).push(this.now());
    this.taskIndex++; this.save(s.id);
  }

  // Phase 3 / 4: the real app, with the study bar on top
  triesOf(w: string): number { return Math.min(this.study.state()?.tries?.[w] ?? 0, this.step()?.tries ?? 3); }
  anyTries(s: StudyStep): boolean { return (s.signs ?? []).some(w => this.triesOf(w) > 0); }
  nextSign(s: StudyStep): string | undefined { return (s.signs ?? []).find(w => this.triesOf(w) < (s.tries || 3)); }
  appDone(s: StudyStep): boolean { return !this.nextSign(s); }
  openLearn(s: StudyStep): void { this.router.navigate(['/learn'], { queryParams: { sign: this.nextSign(s) } }); }
  openStory(): void { this.router.navigateByUrl('/practice'); }
  private startPoll(): void { this.stopPoll(); this.poll = setInterval(() => this.study.refresh(), 5000); }
  private stopPoll(): void { clearInterval(this.poll); this.poll = undefined; }

  // not eligible / declined
  private endAndSignOut(msg: string[]): void {
    this.ended = msg; this.countdown = 8;
    this.timer = setInterval(() => { if (--this.countdown <= 0) this.signOut(); }, 1000);
  }
  signOut(): void {
    clearInterval(this.timer);
    this.study.clear(); this.auth.logout();
    if (this.auth.guestMode) location.assign('/'); else this.router.navigateByUrl('/welcome');
  }

  // a sign task survives a closed browser (this device only)
  private key(id: string): string { return `mouna_study_task_${this.study.state()?.participant}_${id}`; }
  private save(id: string): void { try { localStorage.setItem(this.key(id), JSON.stringify({ i: this.taskIndex, t: this.triesDone, log: this.log })); } catch { /* private mode */ } }
  private restore(id: string): { i: number; t: number; log: Record<string, string[]> } | null { try { return JSON.parse(localStorage.getItem(this.key(id)) || 'null'); } catch { return null; } }
  private forget(id: string): void { try { localStorage.removeItem(this.key(id)); } catch { /* private mode */ } }
}
