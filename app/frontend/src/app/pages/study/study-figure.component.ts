import { Component, OnDestroy, OnInit } from '@angular/core';
import { JourneyDiagramComponent } from '../../shared/components/journey-diagram/journey-diagram.component';

/** Standalone, sign-in-free "How Mouna works" figure for study materials
 * (participant briefing, slides, paper). Same component the app shows on /how.
 * Export: scripts in docs/study/README.md (headless Chrome -> PNG and PDF). */
@Component({
  selector: 'app-study-figure',
  standalone: true,
  imports: [JourneyDiagramComponent],
  template: `
    <div class="min-h-screen bg-background text-ink flex items-start justify-center">
      <div id="figure" class="w-[1360px] max-w-full px-10 py-9">
        <div class="flex items-end justify-between gap-6 mb-6">
          <div>
            <p class="text-xs font-semibold uppercase tracking-[0.14em] text-teal mb-2">How Mouna works</p>
            <h1 class="font-display text-[34px] leading-tight text-ink">Start with a sign. Build a conversation with confidence.</h1>
          </div>
          <img src="brand/mouna-logo.png" alt="mouna" class="h-12 w-auto shrink-0 dark:hidden" />
          <img src="brand/mouna-logo-dark.png" alt="mouna" class="h-12 w-auto shrink-0 hidden dark:block" />
        </div>
        <app-journey-diagram [here]="0" [minSigns]="5" />
      </div>
    </div>
  `,
})
export class StudyFigureComponent implements OnInit, OnDestroy {
  /** Light by default (print, slides, paper); ?theme=dark for a dark version.
   * The app's own theme is put back when leaving the page. */
  private hadDark = false;
  ngOnInit(): void {
    const root = document.documentElement;
    this.hadDark = root.classList.contains('dark');
    const dark = new URLSearchParams(location.search).get('theme') === 'dark';
    root.classList.toggle('dark', dark);
  }
  ngOnDestroy(): void { document.documentElement.classList.toggle('dark', this.hadDark); }
}
