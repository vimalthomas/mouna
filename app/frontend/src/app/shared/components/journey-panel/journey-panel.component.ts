import { Component, OnInit, inject } from '@angular/core';
import { RouterLink } from '@angular/router';
import { PracticeApiService, PracticePool } from '../../../core/services/practice-api.service';
import { JourneyDiagramComponent } from '../journey-diagram/journey-diagram.component';

/** Top of Home: "How it works" for this learner. Open until stories unlock (the
 * learner is still finding their way), then folded into one link they can reopen. */
@Component({
  selector: 'app-journey-panel',
  standalone: true,
  imports: [RouterLink, JourneyDiagramComponent],
  template: `
    @if (pool) {
      @if (open) {
        <section class="rounded-2xl border border-border/60 bg-surface p-5 sm:p-6">
          <div class="flex flex-col sm:flex-row sm:items-center gap-4 mb-5">
            <div class="flex-1 min-w-0">
              <p class="text-xs font-semibold uppercase tracking-[0.14em] text-teal">How it works</p>
              <p class="text-ink font-medium mt-1.5">{{ hereTitle }}</p>
              @if (!pool.unlocked) {
                <div class="mt-2.5 h-2 max-w-sm rounded-full bg-surface-sunk overflow-hidden" role="progressbar" [attr.aria-valuenow]="learned" [attr.aria-valuemax]="pool.min_signs">
                  <div class="h-full bg-accent rounded-full transition-all" [style.width.%]="unlockPct"></div>
                </div>
              }
            </div>
            <div class="flex items-center gap-3 shrink-0">
              @if (pool.unlocked) {
                <button (click)="open = false" class="text-xs text-ink-faint hover:text-ink underline underline-offset-4 decoration-border">Hide</button>
              }
              <a [routerLink]="nextLink" class="h-11 px-5 rounded-xl bg-accent hover:bg-accent/90 text-white text-sm font-medium flex items-center">{{ nextLabel }}</a>
            </div>
          </div>
          <app-journey-diagram [here]="pool.unlocked ? 2 : 1" [minSigns]="pool.min_signs" />
        </section>
      } @else {
        <button (click)="open = true" class="text-sm text-ink-muted hover:text-ink flex items-center gap-1.5">
          <svg class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M9.1 9a3 3 0 0 1 5.8 1c0 2-3 3-3 3m.1 4h.01M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0Z" /></svg>
          How it works
        </button>
      }
    }
  `,
})
export class JourneyPanelComponent implements OnInit {
  private practiceApi = inject(PracticeApiService);
  pool: PracticePool | null = null;
  open = true;

  ngOnInit(): void {
    this.practiceApi.pool().subscribe({
      next: p => { this.pool = p; this.open = !p.unlocked; },
      error: () => { this.pool = null; },
    });
  }

  get learned(): number { return this.pool?.learned.length ?? 0; }
  get unlockPct(): number { return this.pool ? Math.min(100, (this.learned / Math.max(1, this.pool.min_signs)) * 100) : 0; }
  get hereTitle(): string {
    if (!this.pool) return '';
    if (this.pool.unlocked) return `Stories are open: you've learned ${this.learned} signs.`;
    if (!this.learned) return `Learn ${this.pool.min_signs} signs to unlock your first story.`;
    const left = this.pool.min_signs - this.learned;
    return `${left} more ${left === 1 ? 'sign' : 'signs'} to unlock your first story.`;
  }
  get nextLink(): string { return this.pool?.unlocked ? '/practice' : '/learn'; }
  get nextLabel(): string {
    if (this.pool?.unlocked) return 'Sign a story →';
    return this.learned ? 'Learn your next sign →' : 'Learn your first sign →';
  }
}
