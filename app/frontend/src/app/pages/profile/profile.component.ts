import { Component, OnDestroy, inject } from '@angular/core';
import { RouterLink } from '@angular/router';
import { AccessApiService, AccessMe } from '../../core/services/access-api.service';
import { FormsModule } from '@angular/forms';
import { Subscription } from 'rxjs';
import { UserProfile } from '../../core/models/auth.model';
import { AuthService } from '../../core/services/auth.service';
import { I18nService } from '../../core/services/i18n.service';
import { ThemeService } from '../../core/services/theme.service';
import { LookPickerComponent } from '../../shared/components/look-picker/look-picker.component';
import { SignSkinComponent } from '../../shared/components/sign-skin/sign-skin.component';

/** v5 Profile: things set once -- name, the hand you sign with, the avatar's look, theme and language. */
@Component({
  selector: 'app-profile',
  standalone: true,
  imports: [FormsModule, LookPickerComponent, SignSkinComponent, RouterLink],
  template: `
    <div class="max-w-4xl mx-auto">
      <h1 class="font-display text-3xl text-ink mb-1">Profile</h1>
      <p class="text-sm text-ink-muted mb-6">Set these once; they apply everywhere in Mouna.</p>

      <section class="rounded-xl border border-border/60 bg-surface p-5 mb-4">
        <h2 class="text-sm font-semibold text-ink mb-3">You</h2>
        <div class="grid grid-cols-1 sm:grid-cols-2 gap-4">
          <label class="block">
            <span class="text-xs text-ink-muted">Name</span>
            <div class="flex gap-2 mt-1">
              <input [(ngModel)]="name" [disabled]="auth.isDemoGuest || !!access?.participant" maxlength="80"
                class="flex-1 bg-background border border-border/60 rounded-lg px-3 h-10 text-sm text-ink focus:outline-none focus:border-accent/60 disabled:opacity-50" />
              <button (click)="saveName()" [disabled]="auth.isDemoGuest || !!access?.participant || !name.trim() || name === user?.name"
                class="px-4 h-10 rounded-lg bg-accent text-white text-sm disabled:opacity-40">Save</button>
            </div>
            @if (nameSaved) { <span class="text-[11px] text-emerald-500">Saved</span> }
          </label>
          <div>
            <span class="text-xs text-ink-muted">Email</span>
            <p class="text-sm text-ink mt-3">{{ access?.participant ? 'Study participant, no email' : auth.isDemoGuest ? 'Demo, no sign-in' : user?.email }}</p>
          </div>
        </div>
      </section>

      <!-- study: participant status (read-only) and, for admins, the participants page -->
      @if (auth.isDemoGuest || access?.participant) {
        <section class="rounded-xl border border-border/60 bg-surface p-5 mb-4">
          <h2 class="text-sm font-semibold text-ink">Study code</h2>
          @if (access?.participant) {
            <p class="text-sm text-ink mt-2">Participant {{ access?.participant }} · AI assistance {{ access?.ai ? 'on' : 'off' }}</p>
            <p class="text-xs text-ink-muted mt-3">Not {{ access?.participant }}? Enter your own code to switch.</p>
          } @else {
            <p class="text-xs text-ink-muted mt-1">Taking part in the study? Enter the code the study team gave you. It opens your own profile.</p>
          }
          <form (ngSubmit)="enterCode()" class="flex gap-2 mt-3 max-w-md">
            <input [(ngModel)]="codeInput" name="code" placeholder="XXXX-XXXX" maxlength="20" autocomplete="one-time-code" spellcheck="false"
              class="flex-1 bg-background border border-border/60 rounded-lg px-3 h-10 text-sm text-ink uppercase tracking-[0.15em] focus:outline-none focus:border-accent/60" />
            <button type="submit" [disabled]="codeBusy || codeInput.replace('-', '').trim().length < 8" class="px-4 h-10 rounded-lg bg-accent text-white text-sm disabled:opacity-40">{{ codeBusy ? 'Checking…' : 'Enter' }}</button>
          </form>
          @if (codeError) { <p class="text-xs text-red-600 mt-1.5">{{ codeError }}</p> }
        </section>
      }
      @if (access?.admin) {
        <section class="rounded-xl border border-border/60 bg-surface p-5 mb-4">
          <h2 class="text-sm font-semibold text-ink">Study</h2>
          @if (access?.admin) { <a routerLink="/participants" class="inline-block mt-2 text-sm font-medium text-accent hover:underline">Study participants and codes →</a> }
        </section>
      }

      <section class="rounded-xl border border-border/60 bg-surface p-5 mb-4">
        <h2 class="text-sm font-semibold text-ink">The hand you sign with</h2>
        <p class="text-xs text-ink-muted mt-1 mb-3">Left-handed signers lead with the left hand. If that's you, the example signers in Learn and Practice are shown mirrored, so you can copy them directly. Grading works for either hand.</p>
        <div class="flex gap-2" role="radiogroup" aria-label="Dominant hand">
          @for (h of hands; track h.id) {
            <button role="radio" [attr.aria-checked]="hand === h.id" (click)="setHand(h.id)" [disabled]="auth.isDemoGuest"
              class="px-4 h-10 rounded-lg border text-sm font-medium disabled:opacity-50"
              [class]="hand === h.id ? 'bg-accent text-white border-accent' : 'bg-surface-sunk text-ink border-border/60'">{{ h.label }}</button>
          }
          @if (handSaved) { <span class="text-[11px] text-emerald-500 self-center ml-2">Saved</span> }
        </div>
      </section>

      <section class="rounded-xl border border-border/60 bg-surface p-5 mb-4">
        <h2 class="text-sm font-semibold text-ink mb-3">Avatar look</h2>
        <div class="grid grid-cols-1 md:grid-cols-[minmax(0,1fr)_280px] gap-5 items-start">
          <div><app-look-picker [alwaysOpen]="true" />
            <p class="text-xs text-ink-muted mt-3">The 3D avatar that shows signs in Learn and signs your stories in Practice. You can also change this from the "Avatar look" button next to any 3D view.</p></div>
          <app-sign-skin word="who" show="face" label="Preview" />
        </div>
      </section>

      <section class="rounded-xl border border-border/60 bg-surface p-5">
        <h2 class="text-sm font-semibold text-ink mb-3">Display</h2>
        <div class="flex flex-wrap items-center gap-3">
          <button (click)="theme.toggle()" class="px-4 h-10 rounded-lg border border-border/60 bg-surface-sunk text-sm text-ink">{{ theme.isDark() ? 'Dark' : 'Light' }} theme</button>
          <select [value]="i18n.lang()" (change)="i18n.setLang($any($event.target).value)" aria-label="Language"
            class="h-10 bg-surface-sunk border border-border/60 rounded-lg px-3 text-sm text-ink">
            @for (e of langs; track e[0]) { <option [value]="e[0]">{{ e[1] }}</option> }
          </select>
        </div>
      </section>
    </div>
  `,
})
export class ProfileComponent implements OnDestroy {
  private accessApi = inject(AccessApiService);
  access: AccessMe | null = null;
  auth = inject(AuthService);
  theme = inject(ThemeService);
  i18n = inject(I18nService);
  readonly langs = Object.entries(this.i18n.languages);
  readonly hands: { id: 'right' | 'left'; label: string }[] = [{ id: 'right', label: 'Right hand' }, { id: 'left', label: 'Left hand' }];
  user: UserProfile | null = null;
  name = '';
  hand: 'right' | 'left' = 'right';
  nameSaved = false;
  handSaved = false;
  private sub: Subscription = this.auth.user$.subscribe(u => {
    this.user = u;
    if (u) { this.name = u.name; this.hand = u.dominant_hand ?? 'right'; }
  });

  constructor() { this.loadAccess(); }
  ngOnDestroy(): void { this.sub.unsubscribe(); }

  codeInput = '';
  codeError = '';
  codeBusy = false;
  /** A one-time study code signs this browser into that participant's profile (switching if someone else was signed in). */
  enterCode(): void {
    this.codeBusy = true; this.codeError = '';
    this.auth.participantLogin(this.codeInput.trim()).subscribe({
      next: () => { try { localStorage.setItem('mouna_seen_welcome', '1'); } catch { /* private mode */ } location.assign('/study'); },
      error: e => { this.codeBusy = false; this.codeError = e?.error?.detail || 'That code didn’t work.'; },
    });
  }

  loadAccess(): void { this.accessApi.me().subscribe({ next: a => this.access = a, error: () => this.access = null }); }

  saveName(): void {
    this.auth.updateMe({ name: this.name.trim() }).subscribe(() => { this.nameSaved = true; setTimeout(() => (this.nameSaved = false), 2000); });
  }

  setHand(h: 'right' | 'left'): void {
    this.hand = h;
    this.auth.updateMe({ dominant_hand: h }).subscribe(() => { this.handSaved = true; setTimeout(() => (this.handSaved = false), 2000); });
  }
}
