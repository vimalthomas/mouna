import { Component, Input } from '@angular/core';

/** The Mouna journey as one picture: Learn signs (a loop of three steps) -> short
 * stories -> conversations, with review bringing signs back. Used on the How it works
 * page and on the standalone study figure (/study/how-it-works). Pure HTML/CSS/SVG,
 * themed with the app tokens, so it stays sharp when exported to PNG or PDF. */
@Component({
  selector: 'app-journey-diagram',
  standalone: true,
  template: `
    <div class="jd">
      <div class="grid grid-cols-1 lg:grid-cols-[1.25fr_auto_1fr_auto_1fr] gap-3 lg:gap-0 items-stretch">

        <!-- 1. learn signs: the per-sign loop -->
        <div class="stage" [class.here]="here === 1">
          <div class="flex items-center gap-2.5">
            <span class="num">1</span>
            <h3 class="title">Learn signs</h3>
            @if (here === 1) { <span class="here-tag">You are here</span> }
          </div>
          <p class="cap">One sign at a time</p>

          <div class="loop">
            <div class="step">
              <svg viewBox="0 0 48 32" class="ico"><rect x="3" y="3" width="42" height="26" rx="5" fill="none" stroke="currentColor" stroke-width="2" opacity=".55"/><circle cx="14" cy="22" r="3" fill="none" stroke="#E07A5F" stroke-width="2"/><path d="M16 19 C 22 8, 32 7, 37 12" fill="none" stroke="#E07A5F" stroke-width="2" stroke-dasharray="3 3"/><path d="M34 9 L38 12.5 L33.5 14" fill="none" stroke="#E07A5F" stroke-width="2" stroke-linecap="round"/></svg>
              <p class="st">Watch</p>
            </div>
            <span class="arr">→</span>
            <div class="step">
              <svg viewBox="0 0 48 32" class="ico" fill="none" stroke="currentColor" stroke-width="2"><path d="M12 4h-6v6M36 4h6v6M12 28h-6v-6M36 28h6v-6" opacity=".6"/><circle cx="24" cy="13" r="4.5" opacity=".75"/><path d="M16 27c1-6 15-6 16 0" opacity=".75"/><circle cx="36" cy="8" r="5" fill="#3E8A8D" stroke="none"/><path d="M33.8 8l1.6 1.6 2.8-3.2" stroke="#fff" stroke-width="1.6"/></svg>
              <p class="st">Get set</p>
            </div>
            <span class="arr">→</span>
            <div class="step">
              <svg viewBox="0 0 60 32" class="ico wide"><circle cx="13" cy="16" r="9" fill="none" stroke="currentColor" stroke-width="2" opacity=".6"/><circle cx="13" cy="16" r="5" fill="#E5484D"/><text x="26" y="21" font-size="12" fill="#7A6CD0" font-family="Newsreader, Georgia, serif">3·2·1</text></svg>
              <p class="st">Your turn</p>
            </div>
          </div>

          <!-- feedback + back-arrow -->
          <div class="fb">
            <svg viewBox="0 0 24 24" class="w-4 h-4 shrink-0 text-accent" fill="none" stroke="currentColor" stroke-width="2.2"><path d="M20 12a8 8 0 1 1-2.3-5.6M20 4v5h-5" stroke-linecap="round" stroke-linejoin="round"/></svg>
            <div class="min-w-0">
              <p class="text-[12.5px] text-ink"><b>Feedback on each part</b></p>
              <p class="parts"><span class="ok">✓ Handshape</span><span class="ok">✓ Location</span><span class="fix">! Palm</span><span class="ok">✓ Movement</span></p>
            </div>
          </div>
        </div>

        <!-- connector 1 -> 2 -->
        <div class="conn">
          <span class="conn-arrow">→</span>
          <span class="conn-label">{{ minSigns }} signs</span>
        </div>

        <!-- 2. stories -->
        <div class="stage" [class.here]="here === 2">
          <div class="flex items-center gap-2.5">
            <span class="num">2</span>
            <h3 class="title">Sign short stories</h3>
            @if (here === 2) { <span class="here-tag">You are here</span> }
          </div>
          <p class="cap">Made from your signs</p>
          <div class="story">
            <p class="text-[13px] text-ink">"Mother finished cooking. Now, eat."</p>
            <div class="chips">
              <span class="chip done">MOTHER</span><span class="chip done">COOK</span><span class="chip done">FINISH</span>
              <span class="sep">·</span>
              <span class="chip cur">NOW</span><span class="chip">EAT</span>
            </div>
          </div>
        </div>

        <!-- connector 2 -> 3 -->
        <div class="conn">
          <span class="conn-arrow">→</span>
        </div>

        <!-- 3. conversations -->
        <div class="stage" [class.here]="here === 3">
          <div class="flex items-center gap-2.5">
            <span class="num">3</span>
            <h3 class="title">Converse with confidence</h3>
            @if (here === 3) { <span class="here-tag">You are here</span> }
          </div>
          <p class="cap">With real people</p>
          <div class="convo">
            <svg viewBox="0 0 160 70" class="w-full max-w-[220px] mx-auto block" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round">
              <circle cx="38" cy="18" r="9" class="text-ink-muted"/><path d="M20 62c2-16 34-16 36 0" class="text-ink-muted"/>
              <circle cx="122" cy="18" r="9" class="text-teal"/><path d="M104 62c2-16 34-16 36 0" class="text-teal"/>
              <path d="M60 30 q 20 -14 40 0" stroke="#7A6CD0" stroke-dasharray="4 4"/><path d="M95 25 l6 5 -7 3" stroke="#7A6CD0"/>
              <path d="M100 44 q -20 14 -40 0" stroke="#3E8A8D" stroke-dasharray="4 4"/><path d="M65 49 l-6 -5 7 -3" stroke="#3E8A8D"/>
            </svg>
          </div>
        </div>
      </div>

      <!-- review loop back to the start -->
      <div class="review">
        <svg viewBox="0 0 24 24" class="w-5 h-5 shrink-0" fill="none" stroke="currentColor" stroke-width="2"><path d="M4 12a8 8 0 1 0 2.3-5.6M4 4v5h5" stroke-linecap="round" stroke-linejoin="round"/></svg>
        <p><b>Signs come back for review</b> before they fade</p>
      </div>
    </div>
  `,
  styles: [`
    .jd { color: rgb(var(--color-ink)); }
    .stage { border: 1px solid rgb(var(--color-border) / .7); background: rgb(var(--color-surface)); border-radius: 18px; padding: 18px 18px 14px; display: flex; flex-direction: column; }
    .stage.here { border-color: rgb(var(--color-accent) / .7); box-shadow: 0 0 0 1px rgb(var(--color-accent) / .3); }
    .num { width: 28px; height: 28px; border-radius: 999px; background: rgb(var(--color-accent)); color: #fff; font-size: 13px; font-weight: 700; display: grid; place-items: center; flex: none; }
    .title { font-size: 17px; font-weight: 600; margin: 0; }
    .here-tag { font-size: 11px; font-weight: 700; color: rgb(var(--color-accent)); }
    .cap { font-size: 12.5px; color: rgb(var(--color-ink-muted)); margin: 4px 0 12px; }
    .foot { font-size: 11.5px; color: rgb(var(--color-ink-faint)); margin-top: auto; padding-top: 10px; }
    .loop { display: flex; align-items: stretch; gap: 4px; }
    .step { flex: 1; min-width: 0; background: rgb(var(--color-surface-sunk)); border-radius: 12px; padding: 8px 6px; text-align: center; }
    .ico { width: 48px; height: 32px; margin: 0 auto 2px; display: block; color: rgb(var(--color-ink-muted)); }
    .ico.wide { width: 60px; }
    .st { font-size: 12.5px; font-weight: 600; margin: 0; }
    .sd { font-size: 10.5px; color: rgb(var(--color-ink-muted)); margin: 1px 0 0; line-height: 1.3; }
    .arr { align-self: center; color: rgb(var(--color-ink-faint)); font-size: 14px; }
    .fb { margin-top: 8px; display: flex; gap: 8px; align-items: flex-start; border: 1px dashed rgb(var(--color-accent) / .45); border-radius: 12px; padding: 8px 10px; }
    .parts { display: flex; flex-wrap: wrap; gap: 4px 8px; margin: 4px 0 0; font-size: 11px; font-weight: 600; }
    .parts .ok { color: #2F855A; } .parts .fix { color: #B7791F; }
    :host-context(.dark) .parts .ok { color: #68D391; } :host-context(.dark) .parts .fix { color: #F6C26B; }
    .conn { display: flex; flex-direction: column; align-items: center; justify-content: center; padding: 0 10px; color: rgb(var(--color-ink-faint)); }
    .conn-arrow { font-size: 26px; line-height: 1; color: rgb(var(--color-accent)); }
    .conn-label { font-size: 11px; text-align: center; line-height: 1.25; margin-top: 4px; }
    @media (max-width: 1023px) { .conn { flex-direction: row; gap: 8px; padding: 2px 0; } .conn-arrow { transform: rotate(90deg); } .conn-label br { display: none; } }
    .story { background: rgb(var(--color-surface-sunk)); border-radius: 12px; padding: 10px 12px; }
    .chips { display: flex; flex-wrap: wrap; align-items: center; gap: 4px; margin-top: 6px; }
    .chip { font-size: 10.5px; font-weight: 700; letter-spacing: .03em; padding: 3px 7px; border-radius: 6px; border: 1px solid rgb(var(--color-border)); color: rgb(var(--color-ink-muted)); }
    .chip.done { background: rgb(var(--color-teal) / .14); border-color: transparent; color: rgb(var(--color-teal)); }
    .chip.cur { background: rgb(var(--color-accent)); border-color: transparent; color: #fff; }
    .sep { color: rgb(var(--color-ink-faint)); }
    .convo { background: rgb(var(--color-surface-sunk)); border-radius: 12px; padding: 10px; }
    .review { margin-top: 12px; display: flex; align-items: center; gap: 10px; border: 1px dashed rgb(var(--color-teal) / .6); color: rgb(var(--color-teal)); border-radius: 14px; padding: 10px 14px; font-size: 13px; }
    .review p { margin: 0; color: rgb(var(--color-ink-muted)); } .review b { color: rgb(var(--color-ink)); }
  `],
})
export class JourneyDiagramComponent {
  /** Which stage to mark "You are here" (0 = none, e.g. the study figure). */
  @Input() here: 0 | 1 | 2 | 3 = 0;
  @Input() minSigns = 5;
}
