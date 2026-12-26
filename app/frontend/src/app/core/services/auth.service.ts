import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { BehaviorSubject, Observable, tap } from 'rxjs';
import { environment } from '../../../environments/environment';
import { AuthResponse, LoginRequest, SignupRequest, UserProfile } from '../models/auth.model';

const ACCESS_TOKEN_KEY = 'mouna_access_token';
const REFRESH_TOKEN_KEY = 'mouna_refresh_token';

@Injectable({ providedIn: 'root' })
export class AuthService {
  private http = inject(HttpClient);
  private baseUrl = environment.apiBaseUrl;

  private userSubject = new BehaviorSubject<UserProfile | null>(null);
  user$ = this.userSubject.asObservable();

  get accessToken(): string | null {
    return localStorage.getItem(ACCESS_TOKEN_KEY);
  }

  get refreshToken(): string | null {
    return localStorage.getItem(REFRESH_TOKEN_KEY);
  }

  /** Guest mode (demo deployment): no login; the backend treats everyone as the shared guest. */
  get guestMode(): boolean {
    return !!(environment as { guestMode?: boolean }).guestMode;
  }

  /** The public demo's shared guest (guest-mode build and nobody signed in) -- not a real sign-in. */
  get isDemoGuest(): boolean {
    return this.guestMode && !this.accessToken;
  }

  get isAuthenticated(): boolean {
    return this.guestMode || !!this.accessToken;
  }

  signup(payload: SignupRequest): Observable<AuthResponse> {
    return this.http
      .post<AuthResponse>(`${this.baseUrl}/auth/signup`, payload)
      .pipe(tap(res => this.storeSession(res)));
  }

  login(payload: LoginRequest): Observable<AuthResponse> {
    return this.http
      .post<AuthResponse>(`${this.baseUrl}/auth/login`, payload)
      .pipe(tap(res => this.storeSession(res)));
  }

  /** Study participants: a one-time code from the study team signs them into their own profile. */
  participantLogin(code: string): Observable<AuthResponse> {
    return this.http
      .post<AuthResponse>(`${this.baseUrl}/auth/participant`, { code })
      .pipe(tap(res => this.storeSession(res)));
  }

  refresh(): Observable<AuthResponse> {
    return this.http
      .post<AuthResponse>(`${this.baseUrl}/auth/refresh`, { refresh_token: this.refreshToken })
      .pipe(tap(res => this.storeSession(res)));
  }

  loadMe(): Observable<UserProfile> {
    return this.http
      .get<UserProfile>(`${this.baseUrl}/users/me`)
      .pipe(tap(user => this.userSubject.next(user)));
  }

  /** v5 Profile: change name / dominant hand. */
  updateMe(patch: Partial<Pick<UserProfile, 'name' | 'dominant_hand'>>): Observable<UserProfile> {
    return this.http
      .patch<UserProfile>(`${this.baseUrl}/users/me`, patch)
      .pipe(tap(user => this.userSubject.next(user)));
  }

  logout(): void {
    localStorage.removeItem(ACCESS_TOKEN_KEY);
    localStorage.removeItem(REFRESH_TOKEN_KEY);
    this.userSubject.next(null);
  }

  private storeSession(res: AuthResponse): void {
    localStorage.setItem(ACCESS_TOKEN_KEY, res.access_token);
    localStorage.setItem(REFRESH_TOKEN_KEY, res.refresh_token);
    this.userSubject.next(res.user);
  }
}
