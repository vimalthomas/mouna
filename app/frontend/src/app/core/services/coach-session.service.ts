import { Injectable, inject } from '@angular/core';
import { BehaviorSubject, Subject, filter, take, timeout, catchError, of } from 'rxjs';
import { environment } from '../../../environments/environment';
import { WebSocketService, ConnectionState, WsConnection } from './websocket.service';
import { CoachingMessage, PrepStep, StepResult } from '../models/sign.model';
import { AuthService } from './auth.service';

@Injectable({ providedIn: 'root' })
export class CoachSessionService {
  private wsService = inject(WebSocketService);
  private authService = inject(AuthService);
  private coachingSubject = new Subject<CoachingMessage>();
  private connection: WsConnection<CoachingMessage> | null = null;

  coaching$ = this.coachingSubject.asObservable();
  sessionState$ = new BehaviorSubject<ConnectionState>('disconnected');
  sessionId$ = new BehaviorSubject<string | null>(null);

  // Live keypoint status from backend
  keypointStatus$ = new Subject<CoachingMessage>();

  /** The sign the session is on, re-sent whenever the connection (re)opens. */
  private targetSign = '';

  startSession(targetSign: string): void {
    this.targetSign = targetSign;
    // URL built per attempt: a reconnect uses the current (possibly refreshed) access token
    this.connection = this.wsService.connect<CoachingMessage>(
      () => `${environment.wsBaseUrl}/ws/coach-frames?token=${encodeURIComponent(this.authService.accessToken || '')}`,
    );
    const conn = this.connection;

    conn.state$.subscribe(state => {
      if (this.connection === conn) this.sessionState$.next(state);
    });

    // Every open, first or after a drop: tell the server which sign we're on (a new
    // server-side session starts empty).
    conn.opened$.subscribe(() => conn.send({ type: 'start_session', target_sign: this.targetSign }));

    conn.messages$.subscribe((msg: any) => {
      if (msg.session_id) {
        this.sessionId$.next(msg.session_id);
      }
      if (msg.type === 'keypoint_status') {
        this.keypointStatus$.next(msg);
      } else {
        this.coachingSubject.next(msg);
      }
    });
  }

  sendFrame(base64Frame: string): void {
    this.connection?.send({ type: 'frame', frame: base64Frame });
  }

  /** Clears the backend's frame buffer so the next prediction covers only
   * frames sent from now on (i.e. exactly the recorded attempt). */
  resetBuffer(): void {
    this.connection?.send({ type: 'reset_buffer' });
  }

  requestPrediction(targetSign: string): void {
    this.connection?.send({ type: 'predict', target_sign: targetSign });
  }

  /** Several manual CP checks answered from ONE window of frames (a prep
   * group like "hand shape & palm"). Resolves with step -> result, or null. */
  checkGroup(targetSign: string, steps: PrepStep[]): Promise<Record<string, StepResult> | null> {
    return new Promise(resolve => {
      this.coaching$
        .pipe(
          filter((msg: any) => msg.type === 'group_result' || msg.type === 'error'),
          take(1),
          timeout(8000),
          catchError(() => of(null)),
        )
        .subscribe((msg: any) => resolve(msg && msg.type === 'group_result' ? msg.results : null));
      this.connection?.send({ type: 'check_group', target_sign: targetSign, steps });
    });
  }

  /** One discrete prep-step check (handshape/location/orientation/hand_count/facial).
   * Resolves with the matching step_result, or null on timeout/error. */
  checkStep(targetSign: string, step: PrepStep): Promise<StepResult | null> {
    return new Promise(resolve => {
      this.coaching$
        .pipe(
          filter((msg: any) => msg.type === 'step_result' && msg.step === step || msg.type === 'error'),
          take(1),
          timeout(8000),
          catchError(() => of(null)),
        )
        .subscribe(msg => resolve(msg && msg.type === 'step_result' ? (msg as StepResult) : null));
      this.connection?.send({ type: 'check_step', target_sign: targetSign, step });
    });
  }

  sendChat(text: string): void {
    this.connection?.send({ type: 'chat', text });
  }

  changeTarget(targetSign: string): void {
    this.targetSign = targetSign;
    this.connection?.send({
      type: 'change_target',
      target_sign: targetSign,
    });
  }

  endSession(): void {
    // Close THIS connection only: a new Learn page may start its own within the second.
    const conn = this.connection;
    if (!conn) return;
    this.connection = null;
    conn.send({ type: 'end_session' });
    setTimeout(() => conn.close(), 1000);
    this.sessionState$.next('disconnected');
    this.sessionId$.next(null);
  }
}
