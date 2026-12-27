import { Component, inject } from '@angular/core';
import { ActivatedRoute } from '@angular/router';
import { environment } from '../../../environments/environment';
import { CriticalPoint, SkinData } from '../../core/models/sign.model';
import { ShowTellComponent } from '../../shared/components/show-tell/show-tell.component';

/** DEV-ONLY harness (route `/__showtell?case=who_as_his`): the show-and-tell component on a captured try from
 * public/__dev/<case>/ (not in git; made from lab/showtell captures). */
@Component({
  selector: 'app-showtellcheck',
  standalone: true,
  imports: [ShowTellComponent],
  template: `<div style="max-width:900px;margin:24px auto;padding:0 16px">
    @if (point) { <app-show-tell [point]="point" [attemptSkin]="skin" [attemptVideoUrl]="tryUrl" [word]="word" [exampleVideoUrl]="exUrl" /> }
  </div>`,
})
export class ShowtellcheckComponent {
  private route = inject(ActivatedRoute);
  point: CriticalPoint | null = null; skin: SkinData | null = null; tryUrl = ''; exUrl = ''; word = '';
  constructor() { this.load(); }
  private async load(): Promise<void> {
    const c = this.route.snapshot.queryParamMap.get('case') || 'who_as_his';
    const t = await (await fetch(`__dev/${c}/try.json`)).json();
    const v = await (await fetch(`${environment.apiBaseUrl}/video/${t.target}`)).json();
    this.word = t.target; this.skin = t.skin; this.tryUrl = `__dev/${c}/try.mp4`;
    this.exUrl = v.video_url.startsWith('http') ? v.video_url : `${environment.apiBaseUrl}${v.video_url}`;
    const crit: CriticalPoint[] = t.critical.filter((x: CriticalPoint) => x.reliable);
    this.point = crit.find(x => x.met === false) ?? crit[0] ?? null;
  }
}
