# Hand Representation & Capture for an ASL Learning App — Practical Reference

**Context:** Mouna v5 teaches ~50 signs. Today each sign is shown as a 3D hand reconstructed by tracking a single webcam clip. That tracking is noisy/occluded for roughly half the signs — especially pronouns and two‑handed contact signs (BOOK, ORANGE). The maintainer is willing to do a **one‑time** clean recording of their own hands and has a rigged 3D hand mesh available, but driving that mesh from noisy tracking currently looks worse than the procedural hand. Budget is small (non‑commercial, individual, not a studio).

**Bottom line up front:** For a 50‑sign teaching app made by one person, **record real high‑resolution video close‑ups and play them back** (optionally on a green screen so the hands float on the app's own background). This is the only option that is simultaneously photoreal, effortless to author, and — crucially — **sidesteps the occlusion problem entirely**, because you never reconstruct hidden joints; you just show the hand that was there. Keep the 3D rigged hand only for the handful of signs where a learner genuinely benefits from rotating the viewpoint, and drive it from a dedicated hand‑tracking sensor (Ultraleap) rather than monocular webcam tracking. Details, tradeoffs, and a step‑by‑step recording protocol follow.

---

## 1. Ways to REPRESENT the hand to a learner

What matters for ASL teaching: **handshape clarity** (can the learner read exactly which fingers are where?), **realism/legibility**, **occlusion behavior**, **two‑handed contact** (does one hand touching/crossing the other read correctly?), **authoring effort**, and **scalability to new signs**.

### A. Real recorded video close‑up (photoreal — just play it)
- **Handshape clarity:** Excellent. The learner sees skin, nails, creases, exact finger curl, and real motion blur that signals speed.
- **Realism:** Maximum — it *is* a human hand.
- **Occlusion:** A non‑issue. When a finger is hidden behind the palm, that is *the correct, true appearance of the sign* — the app isn't trying to recover a joint it can't see, it's just displaying reality. This is the single biggest win over every synthetic option.
- **Two‑handed contact:** Perfect. Hands touching, interlocking, or one brushing the other (ORANGE's squeeze, BOOK's opening palms) is captured exactly as it physically happened.
- **Effort:** Low per sign once a rig/protocol exists — record, trim, maybe key out the background. No rigging, retargeting, or cleanup of joint data.
- **Scalability:** Linear and cheap — a new sign is one more short clip.
- **Cons:** Fixed viewpoint (can't rotate to inspect from another angle); larger asset size than a mesh+animation; the signer's specific hand/skin appears (fine for most learners, and consistent since it's one person).

### B. 3D skinned mesh driven by tracked landmarks (the current approach)
- **Handshape clarity:** Only as good as the tracking. When landmarks are clean it's fine; when they're noisy (the reported half of signs) fingers jitter, interpenetrate, or snap to wrong poses, which actively *teaches the wrong handshape*.
- **Occlusion:** This is the core failure. Monocular trackers like MediaPipe lose fingers that go behind the palm — the model either hallucinates a plausible-but-wrong joint or drops the hand entirely (see §4). The mesh then shows confident nonsense.
- **Two‑handed contact:** Worst case. Two hands occlude *each other*, trackers swap left/right or lose one hand, and the mesh shows hands passing through each other with no real contact.
- **Effort/scalability:** Capture is cheap (a webcam), but per‑sign *cleanup* is expensive and never fully reliable.
- **Verdict:** Good when tracking is clean, structurally fragile exactly where this app fails.

### C. Rigged / mocap‑driven 3D hand
- A rigged mesh animated from a **good** capture source (hand‑tracking sensor, gloves, or hand‑keyed animation) rather than noisy monocular landmarks.
- **Handshape clarity:** Can be very good if the driving data is clean and the rig is well‑weighted.
- **Realism:** Synthetic but controllable; "uncanny" risk is lower for a bare hand than for a full avatar with a face.
- **Occlusion for display:** Solved — once you have a correct joint pose, the renderer draws the hidden fingers correctly and you can even rotate to reveal them. The hard part is *getting* the clean pose in the first place (that's a capture problem, §2).
- **Two‑handed contact:** Still hard. Even with clean per‑hand joints, making two meshes *touch* convincingly (no interpenetration, correct contact point) usually needs manual adjustment per sign.
- **Effort/scalability:** Higher upfront (rig, retarget, clean each take); the payoff is a rotatable, relightable, resizable hand and small assets.

### D. Stylized / low‑poly or cartoon hand
- **Handshape clarity:** Can be *better* than realism for teaching — simplifying skin and emphasizing finger silhouettes reduces visual clutter; this is why many instructional hand diagrams are line‑art. But over‑stylizing (mitten fingers, fused digits) destroys the finger‑level detail ASL depends on.
- **Realism:** Low by design; sidesteps the uncanny valley.
- **Occlusion / two‑handed:** Same geometry problems as any 3D option — stylization doesn't fix tracking.
- **Scalability:** Same pipeline as C.
- **Use:** A good *complement* (clean, friendly look) but it inherits the capture difficulty and isn't a reason to choose synthetic over video.

### E. Skeleton / line overlay on video
- A 2D (or projected 3D) skeleton drawn **on top of** the real video, or beside it.
- **Handshape clarity:** The video carries the truth; the overlay adds a readable abstraction of joint positions and motion paths. Pedagogically strong as an *augmentation*.
- **Occlusion:** The overlay itself suffers tracking occlusion, but because the real video is underneath, a wrong overlay is obvious and non‑fatal — the learner still sees the real hand.
- **Effort:** Low‑moderate (run a tracker on the clean clip for the overlay only).
- **Use:** Excellent as a *layer on top of recommended Option A*, not a standalone representation.

### F. Signing avatars used in the field — what they use and the lessons
- **Vcom3D — SigningAvatar® / Sign Smith Studio® / "Sign 4 Me" app:** The first commercial ASL animation system; a rigged 3D character driven by a notation/scripting pipeline (not live tracking). Research notes its **individual handshapes and signing rhythm often read as unnatural**, and that it leaned toward Signed English rather than true ASL.
- **DePaul University ASL Synthesizer ("Paula"):** A long‑running research avatar; representative of the "finite‑repertoire vs. data‑driven" line of work on making avatar faces and hands legible.
- **JASigning / CWASA (University of East Anglia):** Web‑browser signing avatars driven by SiGML/HamNoSys notation. Comprehension studies found **individual signs are recognized nearly as well as a human's, but whole‑sentence comprehension and clarity drop substantially** versus a human signer.
- **Mimix3D / similar translator apps:** Consumer 3D‑avatar translators; maintenance and ASL‑authenticity are uneven.
- **Kinect‑era sign work:** Used the Kinect depth camera for body/hand skeletons; most of that hardware line is now discontinued (§2).
- **Lessons for this project:**
  1. Avatars struggle most with **handshape fidelity and the subtle timing/facial grammar** of real signing — exactly the detail a 50‑sign *learning* app must get right.
  2. The field's recurring complaint is **low legibility of the animation**, not low resolution. A photoreal human clip starts where avatars are trying to get to.
  3. Avatars earn their keep for **open‑vocabulary generation from text** (unbounded signs). With a *fixed* 50‑sign set, that advantage doesn't apply — you can just record all 50.

**Representation summary:** For a fixed, small vocabulary taught to beginners, recorded video (A), optionally with a skeleton overlay (E), dominates on every axis except "rotatable viewpoint." Synthetic options (B/C/D) only win if viewpoint rotation is a must‑have, and they re‑import the occlusion/contact problems through the capture stage.

---

## 2. How to CAPTURE hands cleanly, one‑time, for ~50 signs — ranked by cost/quality for an individual

> **Prices and product availability change fast and vary by region/reseller — treat every figure below as "verify before buying."** Where a spec couldn't be confirmed from a primary source it's flagged.

### Tier 1 — Plain high‑resolution video close‑up  ★ recommended
- **What it gives:** The finished teaching asset directly, plus (if you ever want it) footage a tracker can run on later. No 3D joints, by design — and for display you don't need them.
- **Cost:** Effectively **$0–$150** if you own a recent phone. Optional extras: tripod/clamp ($15–40), a cheap LED panel or two ($25–60 each), a fabric green screen ($15–40). A modern phone shoots 4K/60.
- **Ease:** Highest. No drivers, SDKs, calibration, or retargeting.
- **Maps to a rig?** Not directly (it's pixels, not joints) — but that's fine for playback, and you can derive an overlay or drive a mesh later by tracking the *clean* clip.
- **Protocol:** full step‑by‑step in §6.

### Tier 2 — Consumer hand‑tracking / depth sensors (only if you need rotatable 3D joints)
Ranked by how cleanly they give usable **3D hand joints** that map to a rig:

1. **Ultraleap / Leap Motion Controller 2** — the only one in this list *purpose‑built for hand skeletons.*
   - Dedicated dual‑IR hand tracker; outputs a full **27‑element per‑hand skeleton** (bones + joints) via Ultraleap's "Hyperion/Gemini" software, which uses a hand *model* and so infers self‑occluded fingers far better than monocular MediaPipe.
   - Secondary specs (unofficial wiki/datasheet): ~160°×160° field of view, ~120 Hz. Original 2013 Leap was measured at sub‑mm for some tasks; **no confirmed accuracy figure exists for the LMC2 specifically**, and accuracy degrades near the edges of the tracking volume.
   - **Price:** launched at **$139 (2023)**; Ultraleap's page has shown "From ~$219," and resellers range roughly **$140–$230** (some list it **discontinued**). *Verify current stock/price before relying on it.*
   - **Maps to a rig:** Yes — joint hierarchy is designed to drive a hand rig; this is its whole purpose.
   - **Weakness for this app:** It's tuned for a hand hovering *above* the sensor in open space. **Two hands in contact and hands rotated edge‑on still occlude each other**, so BOOK/ORANGE remain hard even here.

2. **iPhone TrueDepth (front) / LiDAR (rear) via ARKit / Vision / Record3D**
   - Apple's **Vision hand pose API returns 2D landmarks only (21 points), not 3D joints.** Vision's 3D pose request is **body‑only**. So there is **no first‑party clean‑3D‑hand‑joint API** on iPhone today — getting 3D hand joints means fusing 2D landmarks with depth yourself (undocumented, fiddly).
   - TrueDepth is **designed for faces a few inches away**; a hand at signing distance sits at the edge of its useful range. Apps like **Record3D** capture an RGB‑D stream / export meshes (FBX, glTF, OBJ, PLY, Alembic) but give you depth video, not a clean rigged hand skeleton.
   - **Verdict:** Good depth *video*, **not** a clean hand‑joint source. Don't choose iPhone for rig‑driving data.

3. **Intel RealSense / Microsoft Azure Kinect / Orbbec** — depth cameras giving a point cloud / body skeleton.
   - **Azure Kinect developer kit was discontinued (Oct 2023)**; **Intel wound down much of RealSense (announced 2021)**. Orbbec (e.g. Femto Bolt) uses Microsoft's iToF module as the de‑facto successor.
   - These do **body** skeletons well but are **not** fine‑grained hand‑joint trackers, and the flagship hardware is EOL. **Not recommended** for hands.

### Tier 3 — Data gloves (flex‑sensor / IMU)
- **What they give:** Clean finger joint angles **regardless of visual occlusion** — the sensors are *on* the fingers, so hidden‑behind‑palm is irrelevant to the glove. This is their superpower.
- **Products & rough prices (reseller listings, highly variable — verify):**
  - **StretchSense** (capacitive stretch sensors): Studio Glove listings seen around **$795–$1,995**, Pro/Fidelity tiers **~$3,000–$7,000**.
  - **Manus** (Metagloves Pro, etc.): roughly **$5,000–$12,000+** per configuration, often plus annual software (Manus Core) licensing.
- **Effort:** Calibration per session, glove software, and **retargeting to your rig**. Gloves give *finger pose* but **not absolute hand position/orientation in space** nor **hand‑to‑hand contact** — you'd still need a separate source for wrist position, and contact between two gloved hands isn't sensed.
- **Verdict:** Best‑in‑class for *self‑occlusion of a single hand*, but **cost is wildly out of proportion** to a 50‑sign hobby app, and they don't solve two‑handed contact. Not recommended here.

### Tier 4 — Multi‑camera mocap (markerless or marker‑based)
- **Markerless multi‑cam** (several synchronized cameras + software like a research rig; the Boston University ASLLRP corpus famously used **4 synchronized cameras** including a hand/head close‑up) or **marker‑based** optical mocap (OptiTrack/Vicon‑class).
- Solving occlusion by *seeing the hand from several angles at once* is the technically correct answer, but marker‑based hand mocap and multi‑cam rigs run into **thousands–tens of thousands of dollars**, need calibration and processing expertise, and markers on fingers interfere with contact signs.
- **Feasibility for an individual:** **Not realistic.** Noted here only for completeness.

**Capture summary:** For one person and 50 signs, **Tier 1 (video)** is the right default. Reach into **Tier 2 only for the Ultraleap**, and only for the specific signs where a rotatable 3D hand adds teaching value. Tiers 3–4 are over‑budget and/or don't actually fix two‑handed contact.

---

## 3. Turning a clean recording into the app representation

Three strategies, from simplest to most involved:

### (a) Show the recorded video directly  ★ recommended default
- Trim to the sign, loop it, optionally slow‑mo a copy. Done.
- **Pros:** Zero reconstruction, perfect occlusion/contact, tiny authoring effort, scales linearly.
- **Cons:** Fixed viewpoint; the real hand's appearance is shown (one consistent signer — fine).
- **Green‑screen compositing helps by:** letting the hands float on the app's own background (consistent with UI, no distracting room), enabling clean side‑by‑side or overlay layouts, and allowing a subtle tint/isolation so the handshape silhouette pops. Keying is optional — a plain, evenly‑lit matte wall also reads cleanly — but a green screen gives the most flexible compositing for the least post effort.

### (b) Track the clean recording to drive the existing 3D hand
- Run a tracker on the *clean* clip (far better input than live noisy webcam) and retarget to the rigged mesh.
- **Pros:** Rotatable 3D, small assets, reuses the existing rig.
- **Cons:** Re‑imports monocular occlusion limits — a clean clip reduces jitter but **cannot recover a finger the single camera never saw**. Two‑handed contact still needs manual fixes.
- **Use for:** the subset of one‑handed signs where viewpoint rotation matters and self‑occlusion is mild.

### (c) Hybrid  ★ recommended overall
- **Video is the primary representation for all 50 signs** (always correct). For a *chosen few* signs where rotation genuinely helps a beginner, additionally offer a 3D hand driven from the best available source (clean‑clip tracking, or Ultraleap capture). Optionally overlay a 2D/3D **skeleton** on the video (§1E) for joint/motion emphasis.
- This gives correctness everywhere and "inspectable 3D" where it pays off, without betting the whole app on reconstruction.

### Keeping two‑handed contact correct
- **With video (a):** automatic — contact is physically real in the frame. This alone is a decisive reason to prefer video for BOOK/ORANGE and other contact signs.
- **With 3D (b/c):** contact must be *authored* — snap/constrain the contact point, prevent mesh interpenetration, and verify per sign. Budget manual time for every contact sign; there is no cheap automatic solution at this scale.

---

## 4. Occlusion specifically (the app's core failure)

The failure is "fingers hidden behind the palm," plus hands hiding each other.

| Capture / representation | Does it solve fingers‑behind‑palm? |
|---|---|
| **Recorded video, shown directly** | **Yes, by elimination.** You never reconstruct the hidden finger; you display the true appearance. The sign looks exactly as it should. |
| **Data gloves** | **Yes.** Sensors are on the fingers, so visual occlusion is irrelevant for single‑hand finger pose. (But cost is high and they don't solve hand‑to‑hand contact or absolute position.) |
| **Ultraleap / Leap Motion** | **Partially.** A model‑based IR tracker infers mild self‑occlusion much better than monocular webcam tracking, but **two hands in contact and edge‑on poses still occlude and fail.** |
| **Multi‑camera mocap** | **Yes in principle** (another camera sees what one can't) — but out of budget/feasibility. |
| **Monocular webcam → MediaPipe landmarks (current)** | **No.** Palm‑occlusion is MediaPipe's *dominant* failure mode: its two‑stage design can return **no landmarks at all** when the palm detector can't fire, and self‑occluded fingers (thumb worst) get hallucinated or dropped — recall can fall by roughly half under heavy occlusion. This is precisely why the current app fails on ~half the signs. |
| **iPhone Vision hand pose** | **No for clean 3D** — it's a 2D monocular tracker (no 3D joints), so it inherits monocular occlusion limits. |

**Key insight:** The app's problem is a *reconstruction* problem — trying to recover joints a single camera can't see. **Recorded video removes the reconstruction step, so the problem disappears.** Every synthetic path that keeps reconstruction keeps some version of the problem; only gloves and multi‑cam truly *solve* it at the data level, and both are impractical here.

---

## 5. Concrete RECOMMENDATION for this project

**Primary: switch the default representation to recorded high‑resolution video close‑ups, self‑recorded on a green screen (or evenly‑lit matte backdrop), one clip per sign.** Decisive reasons:
1. It **fixes the stated core failure** (noisy/occluded reconstruction) by not reconstructing anything — most directly for the two hardest categories, **pronouns** (self‑pointing, hand‑to‑body contact) and **two‑handed contact signs** (BOOK, ORANGE).
2. It's the **cheapest and fastest** path for one person: ~$0–$150, no SDK/rig/retarget pipeline, and a new sign is just another short clip (**scales to 50 easily, and beyond**).
3. It's **the most legible** option for beginners — photoreal beats every avatar the field has shipped on handshape fidelity, which is the whole point of a *learning* app.

**Secondary (optional, the "hybrid"): keep the rigged 3D hand for a small, chosen set of signs where rotating the viewpoint genuinely helps**, and drive it from a cleaner source than live webcam — either by tracking the clean recorded clip, or, if you want proper 3D joints, by a one‑time capture with an **Ultraleap / Leap Motion Controller 2 (~$140–$230, verify availability)**. Treat this as a nice‑to‑have, not the backbone. Also consider a **skeleton overlay on the video** (cheap, pedagogically strong) before investing in full 3D.

**Tradeoffs you're accepting:**
- Video gives **no free viewpoint rotation** and **larger assets** than a mesh+animation. For a teaching app this is a good trade — correctness and clarity beat interactivity, and 50 short compressed clips are not large.
- The app shows **one person's hands**. That's consistent and fine; if representation diversity matters later, re‑record or add a second signer.
- **Gloves and multi‑cam are explicitly rejected** here: gloves are 5–50× the budget and still don't solve two‑handed contact or wrist position; multi‑cam mocap isn't realistic for an individual.

**Do this, not that:** Do record clean video now. Don't pour effort into making noisy monocular tracking drive the mesh — the field's own avatar research and MediaPipe's documented occlusion behavior both say that path tops out below "clearly legible," and it's the path already failing.

---

## 6. RECORDING PROTOCOL you can follow this week

Goal: 50 clean, consistent close‑up clips, each showing one sign unambiguously, with correct handshape and (where relevant) two‑handed contact.

### Setup (once)
1. **Camera:** A recent phone is ideal. Set **4K, 60 fps** (60 fps gives clean slow‑mo later). Lock **focus and exposure** manually (tap‑and‑hold on your hand) so they don't hunt mid‑sign. Turn **HDR off** if it causes flicker; keep **white balance fixed**.
2. **Mount:** Phone on a **tripod/clamp**, lens at about **chest/shoulder height**, perfectly still. Any shake ruins keying and reads as sloppy.
3. **Background:** A **green screen** (fabric or paper) 4–5 ft **behind** you, or a plain, evenly‑lit matte wall (no busy texture, nothing green on you). Distance from the backdrop kills shadows and spill.
4. **Lighting:** Light the **subject and the screen separately.** Use soft, even light on your hands from the front (one key light slightly to one side, a fill on the other to open shadows); if using green screen, light the screen **evenly** to one flat luminance so it has no hot spots or shadows. Aim for **bright, shadow‑minimizing, frontal‑ish** light so finger edges are crisp and self‑shadowing is low.
5. **Wardrobe/hands:** Wear a **plain, contrasting, non‑green long sleeve** (so the wrist edge is clean and nothing matches the screen). Remove rings/watch if they distract; keep nails trimmed/neutral. Matte, non‑shiny skin keys best (blot shine).
6. **Framing & distance:** Frame **hands + a bit of forearm**, filling most of the frame, with headroom so hands never clip the edge during the sign's full movement path. Close enough to read finger detail, far enough that the whole motion stays in frame. Keep the hand **angled slightly toward the camera** (not edge‑on) so fingers separate visually and minimize self‑occlusion where the sign allows.

### Per‑sign steps (repeat ×50)
1. **Say/label the sign** off‑camera or in your notes; keep a numbered shot list so files map to signs.
2. **Neutral start:** begin and end each take with hands in a **rest pose**, then perform the sign at **natural speed, once, cleanly.** Don't speed up or slow down the performance itself (slow‑mo is added later from the 60 fps footage) and don't edit mid‑sign.
3. **Two‑handed / contact signs (BOOK, ORANGE, etc.):** angle your torso/hands slightly so **the contact point faces the camera** and the non‑dominant hand doesn't fully hide the dominant one. Do a second take from a **slightly different angle** as insurance for contact clarity.
4. **Pronouns / pointing / body‑contact signs:** include enough of the reference point (e.g., your own chest for pronouns) in frame so the **direction/target of the point is unambiguous.**
5. **Get 2–3 takes** per sign; it's cheaper to over‑capture now than to re‑set lights later.

### What to check (before moving on, and in a review pass)
- **Handshape is unambiguous** at normal size — pause mid‑sign: can you read every finger? If a finger is hidden by the sign's own geometry, that's fine (it's the true sign); if it's hidden only by a bad camera angle, re‑shoot at a better angle.
- **No motion blur so heavy** that the handshape is unreadable at the key moment (raise light / shutter if so).
- **Backdrop is clean and even** (for keying: no shadows, no spill, no green on you); **camera didn't drift.**
- **Full motion stays in frame** start to finish; rest‑pose bookends present.
- **Exposure/focus/white‑balance stayed locked** (no mid‑clip hunting or color shift).
- **Filenames match the shot list** (e.g., `book_take1.mp4`).

### Post (lightweight)
- Trim each clip to the sign (+ short rest bookends), create an optional **slow‑mo** copy from the 60 fps source, and — if you shot green screen — **key out the background** to composite the hands on the app's background. Optionally run a tracker on the clean clip to add a **skeleton overlay** for joint/motion emphasis. Keep originals.

---

## Sources

Prices, availability, and some specs below change frequently and were cross‑checked where possible; figures flagged "verify" could not be confirmed from a primary vendor page at the time of writing.

**Hand‑tracking / depth sensors**
- Ultraleap — Leap Motion Controller 2 datasheet (PDF): https://www.ultraleap.com/datasheets/leap-motion-controller-2-datasheet_issue13.pdf
- Ultraleap — Leap Motion Controller 2 datasheet (reseller mirror): https://cdn.robotshop.com/media/L/Lep/RB-Lep-12/pdf/Leap%20Motion%20Controller%202%20Datasheet.pdf
- Hackster — Ultraleap launches Leap Motion Controller 2 ($139 launch): https://www.hackster.io/news/ultraleap-goes-smaller-lighter-and-higher-resolution-with-the-new-leap-motion-controller-2-6ecf5fc23668
- PR Newswire — Ultraleap launches Leap Motion Controller 2: https://www.prnewswire.com/news-releases/ultraleap-launches-second-generation-of-iconic-hand-tracking-camera--leap-motion-controller-2-301838782.html
- Robotshop — Leap Motion Controller 2 product page: https://www.robotshop.com/products/ultraleap-leap-motion-controller-2
- MDPI Sensors (2025) — comparative accuracy study (edge‑of‑volume degradation): https://www.mdpi.com/1424-8220/25/24/7473
- Apple — VNDetectHumanHandPoseRequest (2D hand landmarks): https://developer.apple.com/documentation/vision/vndetecthumanhandposerequest
- Apple — VNDetectHumanBodyPose3DRequest (3D is body‑only): https://developer.apple.com/documentation/vision/vndetecthumanbodypose3drequest
- Apple WWDC23 — 3D body pose in Vision: https://developer.apple.com/videos/play/wwdc2023/111241/
- Record3D (TrueDepth / LiDAR RGB‑D capture, FBX/glTF/OBJ/PLY/Alembic export): https://apps.apple.com/us/app/id1477716895
- Macworld — TrueDepth is front‑only, short‑range (face scanning): https://www.macworld.com/article/3328516/capture-3d-scanning-app-for-iphone-impressions.html
- Hackaday — Microsoft discontinues Azure Kinect (Oct 2023): https://hackaday.com/2023/08/26/microsoft-discontinues-kinect-again
- The Robot Report — Microsoft ending Azure Kinect DK production: https://www.therobotreport.com/microsoft-ending-production-of-azure-kinect-developer-kit/
- Hackaday — "RealSense no longer makes sense for Intel" (RealSense wind‑down): https://hackaday.com/2021/08/20/realsense-no-longer-makes-sense-for-intel
- Hackster — Orbbec Femto (iToF successor to Azure Kinect module): https://www.hackster.io/news/orbbec-partners-with-microsoft-on-new-indirect-time-of-flight-depth-sensing-camera-models-f1f5576e361d

**Data gloves (prices are reseller listings — verify with vendor quote)**
- Knox Labs — motion‑capture gloves (Manus / StretchSense listings): https://www.knoxlabs.com/collections/motion-capture-gloves
- Knox Labs — StretchSense Studio Glove listing: https://www.knoxlabs.com/products/stretchsense-studio-glove
- StretchSense — MoCap Pro Fidelity price‑change notice: https://www.stretchsense.com/resources/stretchsense-announces-price-change-for-the-mocap-pro-fidelity
- Auganix — Manus Prime II pricing (historical reference): https://www.auganix.org/?p=5805

**Occlusion / MediaPipe behavior**
- Google AI — On‑Device, Real‑Time Hand Tracking with MediaPipe (two‑stage design, self‑occlusion as core challenge): https://research.google/blog/on-device-real-time-hand-tracking-with-mediapipe/
- MediaPipe Hands paper (arXiv 2006.10214): https://arxiv.org/pdf/2006.10214
- Metamorphic‑testing robustness study (recall ~halves under heavy occlusion; thumb worst): https://arxiv.org/pdf/2303.04566
- Evaluation of pose estimation systems for sign language translation (arXiv): https://arxiv.org/pdf/2504.05857v1.pdf

**ASL signing avatars & research**
- OCAD IDRC — Animated signing characters (signing avatars) overview: https://snow.idrc.ocadu.ca/assistive-technology-2/augmentative-processing/animated-signing-characters-signing-avatars/
- Kacorri & Huenerfauth — finite‑repertoire vs. data‑driven facial expressions for ASL avatars (DePaul/CUNY line of work): https://terpconnect.umd.edu/~hernisa/pub/2015-uahci-kacorri-huenerfauth.pdf
- NSF PAR — signing avatar / VR ASL learning study: https://par.nsf.gov/servlets/purl/10462982
- MDPI Information (2022) — signing avatar legibility/appeal limitations: https://www.mdpi.com/2078-2489/13/4/206/htm
- University of East Anglia — CWA / CWASA web signing avatars (JASigning): https://www.uea.ac.uk/groups-and-centres/interactive-graphics-and-audio/projects/interactive-graphics-projects/digital-humans/cwa-signing-avatars
- Vcom3D "Sign 4 Me" app (App Store): https://apps.apple.com/ca/app/sign-4-me/id312882992
- Mimix3D Sign Language Translator (listing): https://www.148apps.com/app/1156035569/

**Video / green‑screen production & ASL recording guidance**
- StudioBinder — green screen lighting setup: https://www.studiobinder.com/blog/green-screen-lighting-setup/
- Videomaker — chroma key essentials (even one‑luminance screen): https://www.videomaker.com/how-to/post-production/visual-effects/compositing/chroma-key
- Adobe — how to use a green screen: https://www.adobe.com/creativecloud/video/discover/how-to-use-green-screen
- Skillshare — green screen / three‑point lighting tips: https://www.skillshare.com/en/blog/green-screen-lighting-tips/
- Storyblocks — how to set up a clean green screen shot: https://www.storyblocks.com/resources/tutorials/how-to-set-up-a-clean-green-screen-shot
- Boston University ASLLRP — multi‑camera (4 synchronized views incl. hand/head close‑up) corpus: https://www.bu.edu/asllrp/av/dai-asllvd.html
- RID VIEWS — ASL video guide and requirements (natural speed, clear framing): https://rid.org/wp-content/uploads/2022/09/VIEWS-ASL-Video-Guide-and-Requirements.pdf
- ASL video recording guidelines (lighting, face/hands visible, eye‑level camera): https://media.asldeafined.com/wp-content/uploads/2025/06/18182821/ASL_Video_Recording_Guidelines.docx.pdf
