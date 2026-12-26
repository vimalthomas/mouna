import { Injectable, inject } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable } from 'rxjs';
import { environment } from '../../../environments/environment';

/** Study access codes: who gets the AI features (AI-worded coach messages, chat, AI stories). */
export interface AccessMe { admin: boolean; ai: boolean; code: string | null; label: string | null; server: { coach: boolean; stories: boolean }; }
export interface AccessCode { id: number; code: string; label: string; created_at: string; revoked: boolean; expires_at: string | null; redeemed_at: string | null; redeemed_by: string | null; }

@Injectable({ providedIn: 'root' })
export class AccessApiService {
  private http = inject(HttpClient);
  private base = `${environment.apiBaseUrl}/access`;

  me(): Observable<AccessMe> { return this.http.get<AccessMe>(`${this.base}/me`); }
  redeem(code: string): Observable<{ ok: boolean; label: string }> { return this.http.post<{ ok: boolean; label: string }>(`${this.base}/redeem`, { code }); }
  list(): Observable<AccessCode[]> { return this.http.get<AccessCode[]>(`${this.base}/codes`); }
  create(count: number, labelPrefix: string, startAt: number, expiresDays: number | null): Observable<AccessCode[]> {
    return this.http.post<AccessCode[]>(`${this.base}/codes`, { count, label_prefix: labelPrefix, start_at: startAt, expires_days: expiresDays });
  }
  revoke(id: number): Observable<{ ok: boolean }> { return this.http.post<{ ok: boolean }>(`${this.base}/codes/${id}/revoke`, {}); }
}
