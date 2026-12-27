import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { environment } from '../../../environments/environment';

/** What this learner may use (admin, AI features, participant label) and, for
 * study admins, the participants and their one-time sign-in codes. */
export interface StudyBlock { set: string; title: string; signs?: string[] }
export interface AccessMe { admin: boolean; ai: boolean; participant: string | null; server: { coach: boolean; stories: boolean };
  study?: { dictionary: StudyBlock; mouna: StudyBlock; tries_per_sign: number } | null; }
export interface StudyParticipant {
  id: number; label: string; ai_enabled: boolean; active: boolean; created_at: string; last_login_at: string | null;
  attempts: number; signs_learned: number; code: { code: string; expires_at: string } | null;
  study?: { dictionary?: StudyBlock; mouna?: StudyBlock };
  session?: { step: string; title: string; status: string; n: number; of: number } | null;
}

@Injectable({ providedIn: 'root' })
export class AccessApiService {
  private http = inject(HttpClient);
  private base = environment.apiBaseUrl;

  me(): Observable<AccessMe> { return this.http.get<AccessMe>(`${this.base}/access/me`); }
  participants(): Observable<StudyParticipant[]> { return this.http.get<StudyParticipant[]>(`${this.base}/study/participants`); }
  addParticipants(count: number): Observable<StudyParticipant[]> { return this.http.post<StudyParticipant[]>(`${this.base}/study/participants`, { count }); }
  newCode(id: number, validHours: number): Observable<StudyParticipant> { return this.http.post<StudyParticipant>(`${this.base}/study/participants/${id}/code`, { valid_hours: validHours }); }
  studySteps(): Observable<{ id: string; title: string }[]> { return this.http.get<{ id: string; title: string }[]>(`${this.base}/study/protocol`); }
  moveStep(id: number, step: string): Observable<StudyParticipant> { return this.http.post<StudyParticipant>(`${this.base}/study/participants/${id}/step`, { step }); }
  answersCsv(): Observable<Blob> { return this.http.get(`${this.base}/study/answers.csv`, { responseType: 'blob' }); }
  update(id: number, patch: { ai_enabled?: boolean; active?: boolean }): Observable<StudyParticipant> { return this.http.patch<StudyParticipant>(`${this.base}/study/participants/${id}`, patch); }
}
