# Clean hand reference plan (separating the hand from the webcam clip)

## Why
The Learn screen's 3D hand is reconstructed per sign by tracking a single webcam
example video. That data is the ceiling: an audit of all 50 practice signs
(`scripts/audit_two_hand_skins.py`, and a hand-found scan) shows **31 of 50 signs
track the hand under 72% of frames**, and for two-handed signs the second hand
often drops out (accident, chair, clothes, paper, work). Picking higher-resolution
clips helps some signs but not the pronouns (ASL Citizen only) and not signs whose
best clip still occludes. No renderer fixes missing/occluded data.

So for a hand that is **consistent and clean across every sign**, the reference
hand should not come from per-sign webcam tracking. It should be produced once,
cleanly, and replayed.

## Two ways to produce a clean reference hand
### A. Rig-driven, clean motion (we already have the rig)
We have a rigged, realistic hand (`lab/handrig`, VR-hands FBX, bones map 1:1 to
MediaPipe). Drive it from **clean** motion instead of noisy live tracking:
- source the motion from the best available capture per sign, heavily smoothed and
  anatomically constrained, OR hand-key the ~50 signs' key poses and interpolate;
- two-handed signs get both hands driven with correct contact (BOOK touching,
  ORANGE squeeze) authored, not tracked.
- Pros: one clean hand for every sign, full control, realistic, scales to new signs
  by authoring motion. Reuses the rig work already done.
- Cons: retarget must be production-quality (thumb, joint clamps, twist — see
  `lab/handrig/drive.html`); authoring/cleaning motion per sign is real work.

### B. Separately recorded hand close-ups
Record each sign as a dedicated **close-up of the hands only**, controlled lighting,
high resolution, hands filling the frame, no body occlusion — then track those.
- Pros: tracking is far easier on a clean close-up; looks real (it is).
- Cons: a recording session per sign; still tracked (could still miss on fast/occluded
  signs, though far less); doesn't scale as cheaply as authored rig motion.

## Recommendation (phased)
1. **Phase 1 — initial show, highest-value signs.** For the Learn screen's primary
   hand, replace the tracked skin with a **clean rig-driven hand** for the signs that
   track worst (the 31 flagged, pronouns included). Author/clean their motion once.
   Keep the tracked skin as a fallback for signs that already track well.
2. **Phase 2 — the learner's own attempt** stays tracked (it must reflect what they
   did) but keeps the robustness we added (bone-length clamps + gating) so it never
   looks broken. Lean on their real video for feedback.
3. **Phase 3 — scale.** New signs get authored rig motion, not a scramble for a clean
   webcam clip.

## What Phase 1 needs (next steps)
- Finish the rig retarget to production quality (thumb special-case, joint-angle
  clamps, twist handling) — start from `lab/handrig/drive.html`.
- Decide the motion source per sign (clean capture vs hand-keyed poses).
- Bundle the rig asset into the app (CC-BY, keep PolyOne credit) and port the
  retarget into `sign-skin`, with clean-rig signs preferred and tracked skin as
  fallback.
- A simple authoring/review loop to sign off each sign's clean hand.

## Status
- Rig + retarget prototype: `lab/handrig/` (loads, maps 1:1, poses a clip; needs polish).
- Tracked-skin robustness shipped: bone-length constraints + gating (sign-skin).
- Example-clip resolution preference shipped (`pick_example_videos.py`) — helps, not a cure.
- Skin-tracking evaluator: `scripts/pick_skin_best.py` (picks the best-tracking clip per sign).
