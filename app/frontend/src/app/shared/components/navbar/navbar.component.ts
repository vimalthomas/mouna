import { Component, inject } from '@angular/core';
import { AsyncPipe } from '@angular/common';
import { Router, RouterLink, RouterLinkActive } from '@angular/router';
import { ThemeService } from '../../../core/services/theme.service';
import { I18nService } from '../../../core/services/i18n.service';
import { TranslatePipe } from '../../../core/pipes/translate.pipe';
import { AuthService } from '../../../core/services/auth.service';
import { AccessApiService } from '../../../core/services/access-api.service';
import { StudyService } from '../../../core/services/study.service';

@Component({
  selector: 'app-navbar',
  standalone: true,
  imports: [RouterLink, RouterLinkActive, TranslatePipe, AsyncPipe],
  template: `
    <!-- Desktop sidebar -->
    <nav class="hidden md:flex w-60 min-w-60 h-screen flex-col bg-surface border-r border-border/70">
      <a routerLink="/" class="relative block px-5 pt-7 pb-6" aria-label="mouna home">
        <img [src]="theme.isDark() ? 'brand/mouna-logo-dark.png' : 'brand/mouna-logo.png'" alt="mouna" class="w-full h-auto" />
        <span class="absolute top-3 right-4 text-[10px] font-semibold tracking-wide px-1.5 py-0.5 rounded bg-accent text-white">v5</span>
      </a>
      <div class="flex-1 px-3 space-y-0.5">
        @for (it of items(); track it.path) {
          <a [routerLink]="it.path" routerLinkActive="nav-active" [routerLinkActiveOptions]="it.exact ? exact : inexact"
            class="flex items-center gap-3 px-3 py-2 rounded-lg text-sm text-ink-muted hover:text-ink hover:bg-surface-sunk transition-colors">
            <svg class="w-[18px] h-[18px]" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.6">
              <path stroke-linecap="round" stroke-linejoin="round" [attr.d]="it.icon" />
            </svg>
            <span>{{ it.label | translate }}</span>
          </a>
        }
      </div>
      <div class="px-4 pb-5 pt-4 border-t border-border/70 space-y-3">
        @if (auth.user$ | async; as user) {
          <div class="flex items-center gap-1 px-1">
            <a routerLink="/profile" routerLinkActive="bg-surface-sunk" title="Profile" class="flex items-center gap-3 min-w-0 flex-1 rounded-lg p-1 -m-1 hover:bg-surface-sunk transition-colors">
              <span class="shrink-0 w-8 h-8 rounded-full bg-surface-sunk text-ink-muted text-xs font-semibold flex items-center justify-center uppercase">{{ initials(user.name || user.email) }}</span>
              <div class="min-w-0 flex-1">
                <p class="text-sm text-ink truncate">{{ user.name || 'You' }}</p>
                <p class="text-[11px] text-ink-faint truncate">{{ auth.isDemoGuest ? 'Guest · Profile' : 'Profile & settings' }}</p>
              </div>
            </a>
          </div>
        }
        <!-- signed in (study team or a participant): log out; guest: sign in (study team only) -->
        @if (auth.accessToken) {
          <button (click)="onLogout()" class="w-full h-8 px-2.5 rounded-lg border border-border/70 text-ink-muted hover:text-ink flex items-center gap-2 text-xs transition-colors">
            <svg class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.6"><path stroke-linecap="round" stroke-linejoin="round" d="M15.75 9V5.25A2.25 2.25 0 0 0 13.5 3h-6a2.25 2.25 0 0 0-2.25 2.25v13.5A2.25 2.25 0 0 0 7.5 21h6a2.25 2.25 0 0 0 2.25-2.25V15M12 9l-3 3m0 0 3 3m-3-3h12.75" /></svg> Log out
          </button>
        } @else if (auth.guestMode) {
          <a routerLink="/login" class="w-full h-8 px-2.5 rounded-lg border border-border/70 text-ink-muted hover:text-ink flex items-center gap-2 text-xs transition-colors">
            <svg class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.6"><path stroke-linecap="round" stroke-linejoin="round" d="M8.25 9V5.25A2.25 2.25 0 0 1 10.5 3h6a2.25 2.25 0 0 1 2.25 2.25v13.5A2.25 2.25 0 0 1 16.5 21h-6a2.25 2.25 0 0 1-2.25-2.25V15m-3 0 3-3m0 0-3-3m3 3H3" /></svg> Sign in <span class="text-ink-faint">(study team)</span>
          </a>
        }
        <div class="flex items-center gap-2 px-1">
          <button (click)="theme.toggle()" [attr.aria-label]="theme.isDark() ? 'Switch to light mode' : 'Switch to dark mode'"
            class="h-8 px-2.5 rounded-lg border border-border/70 text-ink-muted hover:text-ink flex items-center gap-1.5 text-xs transition-colors">
            @if (theme.isDark()) {
              <svg class="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z" /></svg> Dark
            } @else {
              <svg class="w-3.5 h-3.5" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="4" /><path stroke-linecap="round" d="M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></svg> Light
            }
          </button>
          <select [value]="i18n.lang()" (change)="i18n.setLang($any($event.target).value)" aria-label="Language"
            class="h-8 flex-1 min-w-0 bg-transparent border border-border/70 rounded-lg px-2 text-xs text-ink-muted focus:outline-none focus:border-accent/60 cursor-pointer">
            @for (entry of langEntries; track entry[0]) { <option [value]="entry[0]">{{ entry[1] }}</option> }
          </select>
        </div>
      </div>
    </nav>

    <!-- Mobile top bar -->
    <header class="md:hidden sticky top-0 z-30 flex items-center justify-between gap-2 px-4 h-14 bg-surface border-b border-border/70">
      <a routerLink="/" class="relative flex items-center" aria-label="mouna home">
        <img [src]="theme.isDark() ? 'brand/mouna-logo-dark.png' : 'brand/mouna-logo.png'" alt="mouna" class="h-7 w-auto" />
        <span class="ml-1 text-[9px] font-semibold px-1 py-0.5 rounded bg-accent text-white">v5</span>
      </a>
      <div class="flex items-center gap-2">
        <button (click)="theme.toggle()" [attr.aria-label]="theme.isDark() ? 'Switch to light mode' : 'Switch to dark mode'" class="w-9 h-9 rounded-lg border border-border/70 text-ink-muted hover:text-ink flex items-center justify-center">
          @if (theme.isDark()) {
            <svg class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8"><path stroke-linecap="round" stroke-linejoin="round" d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8Z" /></svg>
          } @else {
            <svg class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.8"><circle cx="12" cy="12" r="4" /><path stroke-linecap="round" d="M12 2v2m0 16v2M4.9 4.9l1.4 1.4m11.4 11.4 1.4 1.4M2 12h2m16 0h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4" /></svg>
          }
        </button>
        @if (auth.accessToken) {
          <button (click)="onLogout()" title="Log out" aria-label="Log out" class="w-9 h-9 rounded-lg border border-border/70 text-ink-muted hover:text-ink flex items-center justify-center"><svg class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.6"><path stroke-linecap="round" stroke-linejoin="round" d="M15.75 9V5.25A2.25 2.25 0 0 0 13.5 3h-6a2.25 2.25 0 0 0-2.25 2.25v13.5A2.25 2.25 0 0 0 7.5 21h6a2.25 2.25 0 0 0 2.25-2.25V15M12 9l-3 3m0 0 3 3m-3-3h12.75" /></svg></button>
        } @else if (auth.guestMode) {
          <a routerLink="/login" title="Sign in (study team)" aria-label="Sign in" class="w-9 h-9 rounded-lg border border-border/70 text-ink-muted hover:text-ink flex items-center justify-center"><svg class="w-4 h-4" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.6"><path stroke-linecap="round" stroke-linejoin="round" d="M8.25 9V5.25A2.25 2.25 0 0 1 10.5 3h6a2.25 2.25 0 0 1 2.25 2.25v13.5A2.25 2.25 0 0 1 16.5 21h-6a2.25 2.25 0 0 1-2.25-2.25V15m-3 0 3-3m0 0-3-3m3 3H3" /></svg></a>
        }
        @if (auth.user$ | async; as user) {
          <a routerLink="/profile" title="Profile" class="w-9 h-9 rounded-full bg-surface-sunk text-ink-muted text-xs font-semibold flex items-center justify-center uppercase">{{ initials(user.name || user.email) }}</a>
        }
      </div>
    </header>

    <!-- Mobile bottom tab bar -->
    <nav class="md:hidden fixed bottom-0 inset-x-0 z-30 flex bg-surface border-t border-border/70" style="padding-bottom: env(safe-area-inset-bottom)">
      @for (it of items(); track it.path) {
        <a [routerLink]="it.path" routerLinkActive="text-accent" [routerLinkActiveOptions]="it.exact ? exact : inexact"
          class="flex-1 flex flex-col items-center gap-0.5 py-2 text-ink-muted text-[10px] font-medium">
          <svg class="w-6 h-6" fill="none" viewBox="0 0 24 24" stroke="currentColor" stroke-width="1.6"><path stroke-linecap="round" stroke-linejoin="round" [attr.d]="it.icon" /></svg>
          <span>{{ it.label | translate }}</span>
        </a>
      }
    </nav>
  `,
})
export class NavbarComponent {
  theme = inject(ThemeService);
  i18n = inject(I18nService);
  auth = inject(AuthService);
  private router = inject(Router);
  private accessApi = inject(AccessApiService);
  study = inject(StudyService);
  private readonly studyItem = { path: '/study', exact: false, label: 'nav.study', icon: 'M9 12h6m-6 4h6M9 8h6M6.75 3.75h10.5A1.5 1.5 0 0 1 18.75 5.25v14.25a1.5 1.5 0 0 1-1.5 1.5H6.75a1.5 1.5 0 0 1-1.5-1.5V5.25a1.5 1.5 0 0 1 1.5-1.5Z' };
  /** Participants get Study; in the middle of the study the menu is Study only (no skipping ahead). */
  items() {
    const st = this.study.state();
    if (!st) return this.navItems;
    return this.study.inProgress() ? [this.studyItem] : [this.studyItem, ...this.navItems];
  }
  constructor() {
    // a participant mid-study who lands on Home goes back to their study
    if (this.auth.accessToken) this.study.load().subscribe({
      next: st => { if (st.status === 'active' && location.pathname === '/') this.router.navigateByUrl('/study'); },
      error: () => this.study.clear(),
    });
  }
  /** Sign-in is for the study team (the backend refuses anyone else on the guest-mode site);
   * participants come in with their code in Profile. Anyone signed in can log out. */
  langEntries = Object.entries(this.i18n.languages);
  readonly exact = { exact: true };
  readonly inexact = { exact: false };
  readonly navItems = [
    { path: '/', exact: true, label: 'nav.dashboard', icon: 'M3 10.5 12 4l9 6.5V20a1 1 0 0 1-1 1h-5v-6h-6v6H4a1 1 0 0 1-1-1v-9.5Z' },
    { path: '/learn', exact: false, label: 'nav.learn', icon: 'M8 13V5.5a1.5 1.5 0 0 1 3 0V12m0-1.5v-6a1.5 1.5 0 0 1 3 0V12m0-5.5a1.5 1.5 0 0 1 3 0V14a7 7 0 0 1-7 7h-.6a6 6 0 0 1-4.7-2.3L2.6 15.4a1.6 1.6 0 0 1 2.4-2.1L8 16' },
    { path: '/practice', exact: false, label: 'nav.practice', icon: 'M7.5 8.25h9m-9 3.75h6m-9.75 6.75 3-3h11.25A2.25 2.25 0 0 0 20.25 13.5v-7.5A2.25 2.25 0 0 0 18 3.75H6A2.25 2.25 0 0 0 3.75 6v12.75Z' },
    { path: '/dictionary', exact: false, label: 'nav.dictionary', icon: 'M12 6.5C10.5 5.3 8.4 4.5 6 4.5c-1 0-2 .1-3 .4v14c1-.3 2-.4 3-.4 2.4 0 4.5.8 6 2m0-14c1.5-1.2 3.6-2 6-2 1 0 2 .1 3 .4v14c-1-.3-2-.4-3-.4-2.4 0-4.5.8-6 2m0-14v14' },
  ];

  initials(name: string): string {
    const parts = (name || '').split(/[\s@._-]+/).filter(Boolean);
    return ((parts[0]?.[0] ?? '') + (parts[1]?.[0] ?? '')).slice(0, 2) || '·';
  }

  onLogout(): void {
    this.auth.logout();
    this.study.clear();
    // guest-mode site: back to the shared guest (a full reload resets every page's signed-in state)
    if (this.auth.guestMode) location.assign('/');
    else this.router.navigateByUrl('/welcome');
  }
}
