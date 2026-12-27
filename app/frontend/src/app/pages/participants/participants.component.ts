import { Component, OnInit, inject } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { RouterLink } from '@angular/router';
import { AccessApiService, AccessMe, StudyParticipant } from '../../core/services/access-api.service';

/** Study admins: participants (P1, P2, ...) and a fresh one-time code for each session.
 * Only admins see this page or any code. */
@Component({
  selector: 'app-participants',
  standalone: true,
  imports: [FormsModule, RouterLink],
  template: `
    <div class="max-w-5xl mx-auto pt-2">
      <h1 class="font-display text-3xl text-ink">Study participants</h1>
      @if (me && !me.admin) {
        <p class="text-ink-muted mt-3">Only study admins can see this page. <a routerLink="/" class="text-accent">Go home</a></p>
      } @else if (me) {
        <p class="text-ink-muted mt-2">Before each session, make a new code and give it to the participant. A code works once and opens that participant's own profile.
          Participants sign in at <code class="text-ink">/enter</code>.</p>
        @if (!me.server.coach || !me.server.stories) {
          <p class="mt-3 text-sm rounded-lg bg-amber-500/10 border border-amber-500/30 px-3 py-2 text-amber-700 dark:text-amber-300">
            {{ !me.server.coach && !me.server.stories ? 'No AI key is set on this server, so the AI switches won’t do anything yet.' : !me.server.stories ? 'Story writing has no key on this server (GEMINI_API_KEY).' : 'Coach messages have no key on this server.' }}
          </p>
        }

        <div class="mt-6 flex flex-wrap items-end gap-3">
          <label class="text-sm text-ink-muted">Add participants
            <input type="number" min="1" max="100" [(ngModel)]="count" class="block mt-1 h-10 w-24 rounded-lg border border-border/70 bg-surface px-3 text-ink" /></label>
          <button (click)="add()" [disabled]="busy" class="h-10 px-5 rounded-xl bg-accent hover:bg-accent/90 text-white text-sm font-medium disabled:opacity-50">Add {{ nextLabels }}</button>
          <span class="flex-1"></span>
          <label class="text-sm text-ink-muted">New codes last
            <select [(ngModel)]="hours" class="block mt-1 h-10 rounded-lg border border-border/70 bg-surface px-3 text-ink">
              <option [ngValue]="2">2 hours</option><option [ngValue]="24">1 day</option><option [ngValue]="72">3 days</option><option [ngValue]="168">1 week</option>
            </select></label>
          <button (click)="download()" class="h-10 px-4 rounded-xl border border-border/70 text-sm text-ink hover:bg-surface-sunk">Download study answers (CSV)</button>
        </div>
        @if (error) { <p class="mt-3 text-sm text-red-600">{{ error }}</p> }

        <div class="mt-5 rounded-2xl border border-border/60 bg-surface divide-y divide-border/50">
          @for (p of people; track p.id) {
            <div class="px-4 py-3 flex flex-wrap items-center gap-x-5 gap-y-2" [class.opacity-50]="!p.active">
              <span class="w-12 font-semibold text-ink">{{ p.label }}</span>
              @if (p.study?.dictionary && p.study?.mouna) {
                <span class="text-[11px] text-ink-muted w-full sm:w-auto order-last sm:order-none">Dictionary: Set {{ p.study?.dictionary?.set }} ({{ p.study?.dictionary?.title }}) · Mouna: Set {{ p.study?.mouna?.set }} ({{ p.study?.mouna?.title }})</span>
              }
              <div class="min-w-[220px] flex items-center gap-2">
                @if (p.code) {
                  <code class="text-lg tracking-[0.15em] text-ink">{{ p.code.code }}</code>
                  <button (click)="copy(p.code.code)" class="text-xs text-accent hover:underline">{{ copied === p.code.code ? 'Copied' : 'Copy' }}</button>
                  <span class="text-[11px] text-ink-faint">until {{ when(p.code.expires_at) }}</span>
                } @else {
                  <span class="text-sm text-ink-faint">No unused code</span>
                }
              </div>
              <span class="text-xs w-full sm:w-auto order-last sm:order-none" [class]="p.session?.status === 'active' ? 'text-accent' : 'text-ink-muted'">
                Study: {{ p.session ? (p.session.status === 'active' ? 'step ' + p.session.n + ' of ' + p.session.of + ', ' + p.session.title : p.session.status) : 'not started' }}
                @if (steps.length) {
                  <select (change)="move(p, $any($event.target).value); $any($event.target).value = ''" class="ml-2 h-7 rounded border border-border/70 bg-surface text-[11px] text-ink-muted">
                    <option value="">Move to step…</option>
                    @for (s of steps; track s.id) { <option [value]="s.id">{{ s.title }}</option> }
                  </select>
                }
              </span>
              <button (click)="code(p)" [disabled]="!p.active" class="h-8 px-3 rounded-lg border border-border/70 text-xs text-ink hover:bg-surface-sunk disabled:opacity-40">New code</button>
              <span class="flex-1"></span>
              <span class="text-xs text-ink-muted">{{ p.signs_learned }} learned · {{ p.attempts }} tries · {{ p.last_login_at ? 'last in ' + when(p.last_login_at) : 'not signed in yet' }}</span>
              <label class="flex items-center gap-1.5 text-xs text-ink-muted cursor-pointer">
                <input type="checkbox" [checked]="p.ai_enabled" (change)="set(p, { ai_enabled: !p.ai_enabled })" /> AI on
              </label>
              <label class="flex items-center gap-1.5 text-xs text-ink-muted cursor-pointer">
                <input type="checkbox" [checked]="p.active" (change)="set(p, { active: !p.active })" /> Active
              </label>
            </div>
          } @empty {
            <p class="px-4 py-6 text-sm text-ink-muted">No participants yet. Add some above.</p>
          }
        </div>
        <p class="text-xs text-ink-faint mt-3">"AI on": AI coach messages, chat, and new AI stories. Turn it off for a no-AI condition; their profile and progress stay. "Active" off signs them out and stops their codes.</p>
      } @else {
        <p class="text-ink-muted mt-3">Loading…</p>
      }
    </div>
  `,
})
export class ParticipantsComponent implements OnInit {
  private api = inject(AccessApiService);
  me: AccessMe | null = null;
  people: StudyParticipant[] = [];
  steps: { id: string; title: string }[] = [];
  count = 5; hours = 24; busy = false; error = ''; copied = '';

  ngOnInit(): void {
    this.api.me().subscribe({ next: m => { this.me = m; if (m.admin) { this.load(); this.api.studySteps().subscribe({ next: s => this.steps = s }); } }, error: () => this.error = 'Couldn’t reach the server.' });
  }
  load(): void { this.api.participants().subscribe({ next: p => this.people = p }); }
  get nextLabels(): string {
    const n = Math.max(0, ...this.people.map(p => +(p.label.replace(/\D/g, '') || 0))) + 1;
    return this.count > 1 ? `P${n}–P${n + this.count - 1}` : `P${n}`;
  }
  add(): void {
    this.busy = true; this.error = '';
    this.api.addParticipants(this.count).subscribe({ next: () => { this.busy = false; this.load(); }, error: e => { this.busy = false; this.error = e?.error?.detail || 'Couldn’t add participants.'; } });
  }
  code(p: StudyParticipant): void {
    if (p.code && !confirm(`${p.label} already has an unused code. Make a new one? The old code will stop working.`)) return;
    this.api.newCode(p.id, this.hours).subscribe({ next: r => this.people = this.people.map(x => x.id === r.id ? r : x) });
  }
  set(p: StudyParticipant, patch: { ai_enabled?: boolean; active?: boolean }): void {
    if (patch.active === false && !confirm(`Deactivate ${p.label}? They'll be signed out and their codes stop working. Their data stays.`)) { this.load(); return; }
    this.api.update(p.id, patch).subscribe({ next: r => this.people = this.people.map(x => x.id === r.id ? r : x) });
  }
  move(p: StudyParticipant, step: string): void {
    if (!step || !confirm(`Move ${p.label} to "${this.steps.find(s => s.id === step)?.title}"? Their answers so far are kept.`)) return;
    this.api.moveStep(p.id, step).subscribe({ next: r => this.people = this.people.map(x => x.id === r.id ? r : x), error: e => this.error = e?.error?.detail || 'Couldn’t move.' });
  }
  download(): void {
    this.api.answersCsv().subscribe({ next: b => { const a = document.createElement('a'); a.href = URL.createObjectURL(b); a.download = 'mouna_study_answers.csv'; a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 2000); },
      error: () => this.error = 'Couldn’t download the answers.' });
  }
  copy(c: string): void { navigator.clipboard?.writeText(c); this.copied = c; setTimeout(() => this.copied = '', 1500); }
  when(iso: string): string { const d = new Date(iso); return d.toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }); }
}
