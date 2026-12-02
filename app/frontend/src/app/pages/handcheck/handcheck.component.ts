import { Component, inject } from '@angular/core';
import { ActivatedRoute } from '@angular/router';
import { SignSkinComponent } from '../../shared/components/sign-skin/sign-skin.component';

/**
 * DEV-ONLY verification harness (route `/__hand`): renders one sign's 3D skin full-frame,
 * so each sign's hand (and face) can be screenshotted and reviewed for quality/sizing.
 * Query params: ?sign=can&show=hands|all|face&skinFrame=20 (skinFrame freezes one frame).
 * Not linked from the UI; remove the route before shipping if desired.
 */
@Component({
  selector: 'app-handcheck',
  standalone: true,
  imports: [SignSkinComponent],
  template: `
    <div style="width:100vw;height:100vh;margin:0;background:#15171c;display:flex;align-items:center;justify-content:center">
      <div style="width:min(100vw,100vh);height:min(100vw,100vh)">
        <app-sign-skin [word]="sign" [show]="show" aspect="1/1" [speed]="1" [label]="sign" />
      </div>
    </div>
  `,
})
export class HandcheckComponent {
  private route = inject(ActivatedRoute);
  sign = this.route.snapshot.queryParamMap.get('sign') || 'can';
  show = (this.route.snapshot.queryParamMap.get('show') || 'hands') as 'all' | 'hands' | 'face';
}
