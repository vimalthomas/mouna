import { Injectable, computed, inject, signal } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable, tap } from 'rxjs';
import { environment } from '../../../environments/environment';
import { AuthService } from './auth.service';

/** The in-app study session (backend: services/study_session.py, steps in
 * data/references/study_protocol.json). One place that knows where the participant is,
 * shared by the Study page, the menu and the study bar on Learn / Stories. */
export interface StudyQuestion {
  key: string; type: 'choice' | 'likert' | 'text'; text: string; options?: string[];
  scale?: number; low?: string; high?: string; na?: boolean; required?: boolean; group?: string;
}
export interface StudySentence { english: string; gloss: string[] }
export interface StudyStory { title: string; sentences: StudySentence[] }
export interface StudyStep {
  id: string; title: string; kind: 'text' | 'consent' | 'form' | 'signs' | 'story' | 'app' | 'recall' | 'end';
  body?: string[]; button?: string; intro?: string; questions?: StudyQuestion[];
  agree?: { key: string; text: string }[]; decline?: string; screener?: boolean;
  signs?: string[]; tries?: number; video?: 'once' | 'free'; block?: string; app?: 'learn' | 'story';
  story?: StudyStory; stories?: StudyStory[];
}
export interface StudyState {
  participant?: string; status: 'active' | 'ineligible' | 'declined' | 'done'; step: string;
  steps?: StudyStep[]; answers?: Record<string, Record<string, unknown>>; tries?: Record<string, number>;
  messages: { ineligible: string[]; declined: string[] };
}

@Injectable({ providedIn: 'root' })
export class StudyService {
  private http = inject(HttpClient);
  private auth = inject(AuthService);
  private base = environment.apiBaseUrl;

  readonly state = signal<StudyState | null>(null);
  readonly current = computed(() => { const s = this.state(); return s?.steps?.find(x => x.id === s.step) ?? null; });
  /** In the middle of the study: the menu is locked to Study. */
  readonly inProgress = computed(() => this.state()?.status === 'active');

  /** Participants only (anyone else gets a 403, and nothing changes). */
  load(): Observable<StudyState> {
    return this.http.get<StudyState>(`${this.base}/study/me`).pipe(tap(s => this.state.set(s)));
  }

  refresh(): void {
    if (!this.auth.accessToken) { this.state.set(null); return; }
    this.load().subscribe({ error: () => this.state.set(null) });
  }

  submit(step: string, answers: Record<string, unknown> = {}): Observable<StudyState> {
    return this.http.post<StudyState>(`${this.base}/study/me/step`, { step, answers }).pipe(tap(s => this.state.set(s)));
  }

  clear(): void { this.state.set(null); }
}
