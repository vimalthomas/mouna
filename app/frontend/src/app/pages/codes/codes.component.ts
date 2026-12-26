import { Component, OnInit, inject } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { RouterLink } from '@angular/router';
import { AccessApiService, AccessCode, AccessMe } from '../../core/services/access-api.service';

/** Study admins make access codes here and hand one to each participant. A redeemed
 * code switches on the AI features for that participant's account only. */
@Component({
  selector: 'app-codes',
  standalone: true,
  imports: [FormsModule, RouterLink],
  template: `
    <div class="max-w-4xl mx-auto pt-2">
      <h1 class="font-display text-3xl text-ink">Study codes</h1>
      @if (me && !me.admin) {
        <p class="text-ink-muted mt-3">Only study admins can make codes. <a routerLink="/profile" class="text-accent">Back to Profile</a></p>
      } @else if (me) {
        <p class="text-ink-muted mt-2">Give one code to each participant. When they add it in Profile, their account gets the AI coach messages, chat, and AI-written stories.</p>
        @if (!me.server.coach || !me.server.stories) {
          <p class="mt-3 text-sm rounded-lg bg-amber-500/10 border border-amber-500/30 px-3 py-2 text-amber-700 dark:text-amber-300">
            {{ !me.server.coach && !me.server.stories ? 'No AI key is set on this server, so codes won’t switch anything on yet.' : !me.server.stories ? 'Story writing has no key on this server (GEMINI_API_KEY).' : 'Coach messages have no key on this server.' }}
          </p>
        }

        <!-- make codes -->
        <section class="mt-6 rounded-2xl border border-border/60 bg-surface p-5">
          <div class="flex flex-wrap items-end gap-3">
            <label class="text-sm text-ink-muted">How many
              <input type="number" min="1" max="100" [(ngModel)]="count" class="block mt-1 h-10 w-24 rounded-lg border border-border/70 bg-background px-3 text-ink" /></label>
            <label class="text-sm text-ink-muted">Label
              <input type="text" maxlength="20" [(ngModel)]="prefix" class="block mt-1 h-10 w-24 rounded-lg border border-border/70 bg-background px-3 text-ink" /></label>
            <label class="text-sm text-ink-muted">Starting at
              <input type="number" min="0" [(ngModel)]="startAt" class="block mt-1 h-10 w-24 rounded-lg border border-border/70 bg-background px-3 text-ink" /></label>
            <label class="text-sm text-ink-muted">Expires after (days, optional)
              <input type="number" min="1" [(ngModel)]="expiresDays" class="block mt-1 h-10 w-40 rounded-lg border border-border/70 bg-background px-3 text-ink" /></label>
            <button (click)="make()" [disabled]="busy" class="h-10 px-5 rounded-xl bg-accent hover:bg-accent/90 text-white text-sm font-medium disabled:opacity-50">Make codes</button>
          </div>
          <p class="text-xs text-ink-faint mt-2">Labels come out as {{ preview }}. Use participant IDs, not names.</p>
        </section>

        @if (error) { <p class="mt-3 text-sm text-red-600">{{ error }}</p> }

        <!-- the codes -->
        <section class="mt-6">
          <div class="flex items-center justify-between mb-2">
            <h2 class="text-sm font-semibold text-ink">{{ codes.length }} codes · {{ usedCount }} in use</h2>
            @if (codes.length) { <button (click)="copyCsv()" class="text-sm text-accent hover:underline">{{ copied === 'csv' ? 'Copied' : 'Copy all as CSV' }}</button> }
          </div>
          <div class="rounded-2xl border border-border/60 bg-surface divide-y divide-border/50">
            @for (c of codes; track c.id) {
              <div class="px-4 py-3 flex flex-wrap items-center gap-x-4 gap-y-1">
                <span class="w-14 text-sm font-semibold text-ink">{{ c.label || '–' }}</span>
                <code class="text-sm tracking-wide text-ink" [class.line-through]="c.revoked" [class.text-ink-faint]="c.revoked">{{ c.code }}</code>
                <button (click)="copy(c)" class="text-xs text-accent hover:underline">{{ copied === c.code ? 'Copied' : 'Copy' }}</button>
                <span class="flex-1"></span>
                <span class="text-xs" [class]="c.revoked ? 'text-ink-faint' : c.redeemed_by ? 'text-emerald-600 dark:text-emerald-400' : 'text-ink-muted'">{{ status(c) }}</span>
                @if (!c.revoked) { <button (click)="revoke(c)" class="text-xs text-ink-faint hover:text-red-600">Revoke</button> }
              </div>
            } @empty {
              <p class="px-4 py-6 text-sm text-ink-muted">No codes yet.</p>
            }
          </div>
        </section>
      } @else {
        <p class="text-ink-muted mt-3">Loading…</p>
      }
    </div>
  `,
})
export class CodesComponent implements OnInit {
  private api = inject(AccessApiService);
  me: AccessMe | null = null;
  codes: AccessCode[] = [];
  count = 5; prefix = 'P'; startAt = 1; expiresDays: number | null = null;
  busy = false; error = ''; copied = '';

  ngOnInit(): void {
    this.api.me().subscribe({ next: m => { this.me = m; if (m.admin) this.load(); }, error: () => this.error = 'Couldn’t reach the server.' });
  }
  load(): void {
    this.api.list().subscribe({ next: c => { this.codes = c; const n = c.map(x => +(x.label.replace(/\D/g, '') || 0)); this.startAt = n.length ? Math.max(...n) + 1 : 1; } });
  }
  get preview(): string { const w = Math.max(2, String(this.startAt + this.count - 1).length); const f = (k: number) => `${this.prefix}${String(k).padStart(w, '0')}`; return this.count > 1 ? `${f(this.startAt)} … ${f(this.startAt + this.count - 1)}` : f(this.startAt); }
  get usedCount(): number { return this.codes.filter(c => c.redeemed_by && !c.revoked).length; }
  status(c: AccessCode): string {
    if (c.revoked) return 'Revoked';
    if (c.redeemed_by) return `In use by ${c.redeemed_by}`;
    if (c.expires_at && new Date(c.expires_at) < new Date()) return 'Expired';
    return c.expires_at ? `Unused · expires ${new Date(c.expires_at).toLocaleDateString()}` : 'Unused';
  }
  make(): void {
    this.busy = true; this.error = '';
    this.api.create(this.count, this.prefix.trim(), this.startAt, this.expiresDays || null).subscribe({
      next: () => { this.busy = false; this.load(); },
      error: e => { this.busy = false; this.error = e?.error?.detail || 'Couldn’t make codes.'; },
    });
  }
  revoke(c: AccessCode): void {
    if (!confirm(`Revoke ${c.label || c.code}? ${c.redeemed_by ? c.redeemed_by + ' will lose the AI features.' : ''}`)) return;
    this.api.revoke(c.id).subscribe({ next: () => this.load() });
  }
  copy(c: AccessCode): void { navigator.clipboard?.writeText(c.code); this.copied = c.code; setTimeout(() => this.copied = '', 1500); }
  copyCsv(): void {
    const rows = [['label', 'code', 'status'], ...this.codes.map(c => [c.label, c.code, this.status(c)])];
    navigator.clipboard?.writeText(rows.map(r => r.map(v => `"${String(v).replace(/"/g, '""')}"`).join(',')).join('\n'));
    this.copied = 'csv'; setTimeout(() => this.copied = '', 1500);
  }
}
