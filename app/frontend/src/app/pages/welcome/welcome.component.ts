import { Component, OnInit, inject } from '@angular/core';
import { RouterLink } from '@angular/router';
import { JourneyDiagramComponent } from '../../shared/components/journey-diagram/journey-diagram.component';
import { AuthService } from '../../core/services/auth.service';
import { ThemeService } from '../../core/services/theme.service';
import { SignsApiService } from '../../core/services/signs-api.service';
import { environment } from '../../../environments/environment';

/** v5 Home for people who aren't signed in. In five seconds it should answer:
 * what is it (a coach that watches your hands), who is it for (people learning ASL
 * for someone), how does it work (the same three steps as Learn), and why trust it.
 * Designed in the lab first: ~/mouna/mouna-lab/lab/landing/index.html. */
@Component({
  selector: 'app-welcome',
  standalone: true,
  imports: [RouterLink, JourneyDiagramComponent],
  template: `
    <div class="min-h-screen bg-background text-ink">
      <header class="max-w-6xl mx-auto px-4 sm:px-6 py-5 flex items-center justify-between gap-3">
        <img [src]="theme.isDark() ? 'brand/mouna-logo-dark.png' : 'brand/mouna-logo.png'" alt="mouna" class="h-11 w-auto" />
        <div class="flex items-center gap-2">
          <button (click)="theme.toggle()" class="hidden sm:flex h-9 px-3 rounded-lg border border-border/70 text-xs text-ink-muted hover:text-ink items-center">{{ theme.isDark() ? 'Dark' : 'Light' }}</button>
          <a routerLink="/enter" class="hidden sm:flex h-9 px-3 rounded-lg text-sm text-ink-muted hover:text-ink items-center">Study participant?</a>
          @if (!signedIn || demo) {
            <a routerLink="/login" class="hidden sm:flex h-9 px-4 rounded-lg border border-border/70 text-sm text-ink items-center">Sign in</a>
          }
          <a [routerLink]="ctaLink" (click)="enter()" class="h-9 px-4 rounded-lg bg-accent text-white text-sm font-medium flex items-center">{{ headerCta }}</a>
        </div>
      </header>

      <main class="max-w-6xl mx-auto px-4 sm:px-6">
        <!-- 1. what it is: show the coach watching a sign -->
        <section class="pt-6 pb-16 md:pt-10 md:pb-20 grid grid-cols-1 lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)] gap-10 lg:gap-14 items-center">
          <div>
            <h1 class="font-display text-4xl md:text-[3.4rem] leading-[1.08] text-ink">Start with a sign.<span class="block">Build a conversation with confidence.</span></h1>
            <p class="text-lg text-ink-muted mt-5 leading-relaxed max-w-xl">A coach that watches your hands and shows you which part to fix.</p>
            <div class="flex flex-wrap gap-3 mt-8">
              <a [routerLink]="ctaLink" (click)="enter()" class="h-12 px-6 rounded-xl bg-accent hover:bg-accent/90 text-white font-medium flex items-center">{{ cta }}</a>
              <a href="#how" class="h-12 px-6 rounded-xl border border-border/70 text-ink flex items-center">How it works</a>
            </div>
            <p class="text-xs text-ink-faint mt-3">{{ fineprint }} · <a routerLink="/enter" class="underline underline-offset-2 hover:text-ink">Study participant? Enter your code</a></p>
          </div>

          <div>
            <div class="relative">
              <div class="relative rounded-2xl overflow-hidden border border-border/60 bg-black shadow-xl aspect-[4/3]">
                @if (demoVideo) {
                  <video [src]="demoVideo" autoplay muted loop playsinline class="w-full h-full object-cover"
                    (timeupdate)="onDemoTime($event)" (error)="demoVideo = null"></video>
                } @else {
                  <div class="w-full h-full bg-surface-sunk"></div>
                }
                <span class="absolute top-3 left-3 rounded-full bg-black/60 text-white text-xs px-3 py-1">Signing MOTHER</span>
              </div>
              <!-- feedback card: over the video on wide screens, under it on phones -->
              <div class="mt-3 sm:mt-0 sm:absolute sm:right-3 sm:bottom-3 sm:w-64 rounded-2xl bg-surface border border-border/60 sm:border-0 sm:shadow-2xl px-4 py-3" aria-live="polite">
                <p class="text-[13px] font-semibold text-ink mb-1.5">Your sign</p>
                @for (r of demoRows; track r.part) {
                  <div class="flex items-start gap-2 py-1 transition-opacity duration-300" [class.opacity-25]="demoFrac < r.at">
                    <span class="w-[18px] h-[18px] mt-0.5 shrink-0 rounded-full text-white text-[11px] font-bold flex items-center justify-center"
                      [class]="r.ok ? 'bg-emerald-600' : 'bg-amber-500'">{{ r.ok ? '✓' : '!' }}</span>
                    <span class="text-[13px] text-ink leading-snug">{{ r.part }}<span class="block text-xs text-ink-muted">{{ r.note }}</span></span>
                  </div>
                }
              </div>
            </div>
            <p class="text-xs text-ink-faint mt-2.5 text-center">Illustration: the feedback shown here is sample text, not a real score.</p>
          </div>
        </section>

        <!-- 2. how it works: the journey as one picture -->
        <section id="how" class="py-14 border-t border-border/60">
          <h2 class="font-display text-3xl md:text-4xl text-ink mb-8">How it works</h2>
          <app-journey-diagram [here]="0" [minSigns]="5" />
        </section>

        <!-- 3. trust + way in -->
        <section class="py-16 border-t border-border/60 text-center">
          <h2 class="font-display text-3xl md:text-4xl text-ink">Feedback that tells you how sure it is.</h2>
          <p class="text-ink-muted mt-3">A practice companion, not a replacement for Deaf teachers and the Deaf community.</p>
          <a [routerLink]="ctaLink" (click)="enter()" class="inline-flex h-12 px-6 mt-7 rounded-xl bg-accent hover:bg-accent/90 text-white font-medium items-center">{{ cta }}</a>
        </section>
      </main>

      <footer class="border-t border-border/60">
        <div class="max-w-6xl mx-auto px-4 sm:px-6 py-6 text-xs text-ink-faint leading-relaxed">
          A non-commercial research project. Signs from public research datasets (WLASL, ASL Citizen, MS-ASL); sign descriptions checked against ASL-LEX.
          <a href="https://doi.org/10.1145/3706599.3720201" target="_blank" rel="noopener" class="underline underline-offset-2 hover:text-ink">Built from research with late signers.</a>
        </div>
      </footer>
    </div>
  `,
})
export class WelcomeComponent implements OnInit {
  theme = inject(ThemeService);
  private auth = inject(AuthService);
  private signsApi = inject(SignsApiService);
  readonly signedIn = this.auth.isAuthenticated;
  readonly demo = this.auth.guestMode;
  readonly ctaLink = this.signedIn || this.demo ? '/' : '/signup';
  readonly cta = this.signedIn && !this.demo ? 'Continue learning →' : 'Try your first sign →';
  readonly headerCta = this.signedIn && !this.demo ? 'Go to your dashboard' : 'Try your first sign';
  /** Only claim "no sign-up" where it is true (the guest demo). */
  readonly fineprint = this.demo ? '2 minutes · no sign-up · needs a camera' : '2 minutes · free account · needs a camera';

  /** Hero: the example MOTHER clip, with sample feedback revealed as it plays. */
  demoVideo: string | null = null;
  demoFrac = 1;
  readonly demoRows = [
    { part: 'Handshape', note: 'Open hand, fingers spread', ok: true, at: 0.25 },
    { part: 'Location', note: 'Thumb at your chin', ok: true, at: 0.45 },
    { part: 'Palm', note: 'Turn your palm to face the side, not toward you', ok: false, at: 0.65 },
    { part: 'Movement', note: 'Small taps, well done', ok: true, at: 0.85 },
  ];

  ngOnInit(): void {
    this.signsApi.getVideo('mother').subscribe({
      next: res => { this.demoVideo = `${environment.apiBaseUrl}${res.video_url}`; },
      error: () => { this.demoVideo = null; },  // the card still shows, fully revealed
    });
  }

  onDemoTime(e: Event): void {
    const v = e.target as HTMLVideoElement;
    if (v.duration) this.demoFrac = v.currentTime / v.duration;
  }

  /** Going in from Home: in the demo, don't show Home again on the next visit. */
  enter(): void { try { localStorage.setItem('mouna_seen_welcome', '1'); } catch { /* private mode */ } }

}
