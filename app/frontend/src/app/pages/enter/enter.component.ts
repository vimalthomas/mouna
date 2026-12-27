import { Component, inject } from '@angular/core';
import { FormsModule } from '@angular/forms';
import { Router, RouterLink } from '@angular/router';
import { AuthService } from '../../core/services/auth.service';
import { ThemeService } from '../../core/services/theme.service';

/** Study participants sign in here with the one-time code the study team gave them. */
@Component({
  selector: 'app-enter',
  standalone: true,
  imports: [FormsModule, RouterLink],
  template: `
    <div class="min-h-screen bg-background text-ink flex items-center justify-center px-4">
      <div class="w-full max-w-sm">
        <a routerLink="/welcome"><img [src]="theme.isDark() ? 'brand/mouna-logo-dark.png' : 'brand/mouna-logo.png'" alt="mouna" class="h-12 w-auto mx-auto mb-8" /></a>
        <div class="rounded-2xl border border-border/60 bg-surface p-6">
          <h1 class="font-display text-3xl text-ink text-center">Study participant</h1>
          <p class="text-sm text-ink-muted text-center mt-2">Enter the code the study team gave you.</p>
          <form (ngSubmit)="go()" class="mt-6">
            <input [(ngModel)]="code" name="code" autocomplete="one-time-code" autocapitalize="characters" spellcheck="false" maxlength="20"
              placeholder="XXXX-XXXX" aria-label="Study code"
              class="w-full h-14 text-center text-2xl tracking-[0.2em] uppercase rounded-xl bg-background border border-border/70 text-ink focus:outline-none focus:border-accent/60" />
            @if (error) { <p class="text-sm text-red-600 mt-2 text-center">{{ error }}</p> }
            <button type="submit" [disabled]="busy || code.replace('-', '').trim().length < 8"
              class="w-full h-12 mt-4 rounded-xl bg-accent hover:bg-accent/90 text-white font-medium disabled:opacity-40">{{ busy ? 'Signing in…' : 'Start' }}</button>
          </form>
        </div>
        <p class="text-xs text-ink-faint text-center mt-4">Each code works once. If yours doesn't work, ask the study team for a new one.</p>
      </div>
    </div>
  `,
})
export class EnterComponent {
  theme = inject(ThemeService);
  private auth = inject(AuthService);
  private router = inject(Router);
  code = ''; busy = false; error = '';

  go(): void {
    this.busy = true; this.error = '';
    this.auth.participantLogin(this.code.trim()).subscribe({
      next: () => { try { localStorage.setItem('mouna_seen_welcome', '1'); } catch { /* private mode */ } this.router.navigateByUrl('/study'); },
      error: e => { this.busy = false; this.error = e?.error?.detail || 'That code didn’t work.'; },
    });
  }
}
