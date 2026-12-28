import { Injectable } from '@angular/core';
import { webSocket, WebSocketSubject } from 'rxjs/webSocket';
import { BehaviorSubject, EMPTY, Observable, Subject, defer, throwError, timer } from 'rxjs';
import { repeat, retry } from 'rxjs/operators';

export type ConnectionState = 'connecting' | 'connected' | 'disconnected';

export interface WsConnection<T> {
  messages$: Observable<T>;
  state$: Observable<ConnectionState>;
  /** Fires on every successful open, including reconnects (re-send any session setup here). */
  opened$: Observable<void>;
  /** Sends only while connected; messages during a reconnect are dropped, not queued. */
  send: (data: unknown) => void;
  close: () => void;
}

@Injectable({ providedIn: 'root' })
export class WebSocketService {
  /** Keeps reconnecting until close() is called: after an error AND after a clean close
   * (a proxy or server closing the socket used to end the connection for good). The URL
   * is rebuilt on every attempt so a refreshed access token is used. */
  connect<T>(url: string | (() => string)): WsConnection<T> {
    const state = new BehaviorSubject<ConnectionState>('connecting');
    const opened = new Subject<void>();
    let retryAttempt = 0;
    let closedByUs = false;
    let ws: WebSocketSubject<T> | null = null;

    const backoff = () => {
      retryAttempt++;
      state.next('connecting');
      return timer(Math.min(1000 * Math.pow(2, retryAttempt - 1), 15000));
    };

    const messages$ = defer(() => {
      ws = webSocket<T>({
        url: typeof url === 'function' ? url() : url,
        openObserver: {
          next: () => {
            retryAttempt = 0;
            state.next('connected');
            opened.next();
          },
        },
        closeObserver: {
          next: () => state.next('disconnected'),
        },
      });
      return ws;
    }).pipe(
      retry({ delay: err => (closedByUs ? throwError(() => err) : backoff()) }),
      repeat({ delay: () => (closedByUs ? EMPTY : backoff()) }),
    );

    return {
      messages$,
      state$: state.asObservable(),
      opened$: opened.asObservable(),
      send: (data: unknown) => {
        if (state.value === 'connected') ws?.next(data as T);
      },
      close: () => {
        closedByUs = true;
        ws?.complete();
        state.next('disconnected');
      },
    };
  }
}
