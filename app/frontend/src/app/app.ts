import { Component, inject, signal } from '@angular/core';
import { NavigationEnd, Router, RouterOutlet } from '@angular/router';
import { filter } from 'rxjs';
import { NavbarComponent } from './shared/components/navbar/navbar.component';
import { StudyBarComponent } from './shared/components/study-bar/study-bar.component';
import { ThemeService } from './core/services/theme.service';
import { AuthService } from './core/services/auth.service';

const STANDALONE_ROUTES = ['/login', '/signup', '/welcome', '/__hand', '/study/how-it-works', '/enter'];  // no sidebar (/__hand = dev render harness)

@Component({
  selector: 'app-root',
  imports: [RouterOutlet, NavbarComponent, StudyBarComponent],
  template: `
    @if (isStandalone()) {
      <router-outlet />
    } @else {
      <div class="flex flex-col md:flex-row h-screen bg-background">
        <app-navbar />
        <div class="flex-1 min-w-0 flex flex-col min-h-0">
          <app-study-bar />
          <main class="flex-1 overflow-y-auto p-4 sm:p-6 md:p-8 pb-24 md:pb-8">
            <router-outlet />
          </main>
        </div>
      </div>
    }
  `,
})
export class App {
  private theme = inject(ThemeService);
  private router = inject(Router);
  private authService = inject(AuthService);

  isStandalone = signal(STANDALONE_ROUTES.includes(this.router.url));

  constructor() {
    this.router.events
      .pipe(filter((event): event is NavigationEnd => event instanceof NavigationEnd))
      .subscribe(event => {
        this.isStandalone.set(STANDALONE_ROUTES.includes(event.urlAfterRedirects.split('?')[0]));
      });

    if (this.authService.guestMode) {
      this.authService.loadMe().subscribe({ error: () => {} });   // the shared guest
    } else if (this.authService.isAuthenticated) {
      this.authService.loadMe().subscribe({ error: () => this.authService.logout() });
    }
  }
}
