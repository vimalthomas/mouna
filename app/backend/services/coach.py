"""The coach: turns each graded try into one short, history-aware message.

    measure (score_attempt) -> remember (Attempt.parts/coach_*) -> decide (coach_policy)
    -> word it (template now; Gemini a moment later if this learner has AI on)

The rules decide WHEN the coach speaks and ABOUT WHAT; Gemini only decides HOW.
The grade always comes from the app's own checks. Prototyped and tuned in the
lab's coach simulator (mouna-lab/lab/coach).
"""
import asyncio
import json
import logging

from config import settings
from services.coach_policy import LABEL, TRUSTED, Decision

logger = logging.getLogger(__name__)

AI_TIMEOUT_S = 12

SYSTEM = """You are the coach inside Mouna, an app where adults practise American Sign Language signs in front of their camera.

The screen already shows the example video, the sign's description and the step instructions. Call it "the example" (never "the model" or "the video"). Never restate them and never describe the whole sign. Talk only about this try compared with the learner's last try and the target.

The app's own measurements are the grade. Never contradict them and never add new problems they didn't report. Talk about the focus part only (you may also acknowledge parts that were just fixed). Never claim more than the checks show: no "perfect", "natural", "fluent" or "native-like".

"right_at_start_position" lists parts that were right when the learner held the start position in Get set. If the focus part is in it, the start was right and it changed DURING the sign: say exactly that ("you started in the right place; during the sign...").

How sure the checks are is given as "certainty". Low: this check sometimes flags correct signing, so phrase it as worth a look ("it looked like...", "check whether..."). Medium or high: it has been flagged on several tries in a row, so you can be more direct.

Voice: warm, plain, specific, like a patient Deaf-community ASL tutor sitting next to the learner. One or two short sentences. No lists, no emojis, no exclamation-mark cheerleading, no "Great job". Don't repeat phrases from the coach's previous messages; vary how you say things.

What each kind means:
- welcome: they are back on this sign; mention, lightly, what to watch from last time.
- correction: a miss; say what looked off and one concrete thing to change. If no part is named (focus_part "none"), say it didn't match yet and, if "looks_like" is given, that it looked more like that sign.
- explain: the same part (or, with focus_part "none", the whole sign) missed twice in a row; explain how to check it (e.g. pause the example at its first moment and copy where the hand starts), not just "try again".
- stuck: flagged three times; acknowledge it's tricky, normalise it, and invite them to pick one of the options shown under your message (don't list them).
- praise: something just got fixed; name it specifically. If no part is named, the whole sign matched after a miss: acknowledge that turnaround.
- milestone: the sign now counts as learned (right in 3 of the last 5 tries); one line of real acknowledgement, without overclaiming.
When "key_detail" is given, it is the one thing that makes this sign (focus_part "critical" means it was missed). Talk about it in your own words, using "measured" to say concretely how far off and which way to move (turn shoulder widths into everyday sizes: 0.1 is about a finger's width, 0.3 about a hand's width). Use "earlier_tries_this_session" (each try: {"met", "value"}, oldest first; for distances smaller is closer) and "key_detail_last_session" to say honestly whether they are getting closer, holding steady or slipping, and acknowledge real progress. Never invent a measurement or a direction that isn't given.
When "nothing_flagged_but_not_right" is given, the try was close but every part the app checks looked right: say what was right, then that what's left is probably the movement (mention "movement_hint" only as a hint) or the face ("brows", if given), which the app can't check yet, and suggest comparing those with the example. Never invent a specific problem.
Return JSON only: {"message": string, "focus_part": "critical" | "handshape" | "location" | "palm" | "movement" | "none"}."""

TEMPLATES = {
    "welcome": ["Welcome back. Last time the {f} was the tricky part, so keep an eye on it."],
    "correction": ["Close. The {f} needs work: {note}.", "Your {f} was off: {note}. Change that one thing and try again."],
    # the sign's own key detail (critical point), said in its own words
    "correction_critical": ["The key to this sign: {note}.", "One thing makes this sign: {note}. Try that."],
    "praise_critical": ["You got the key detail this time. That was the hard part.", "That's the key detail, right this time."],
    "explain_critical": ["Still the key detail: {note}. Tap \"Show me the moment\" to see it in the example.",
                         "Same key detail again: {note}. Watch that moment in the example, then copy it."],
    "correction_drift": ["You started in the right place; during the sign {note}.",
                         "Your start position was right. Partway through, {note}."],
    "correction_soft": ["Worth a look: {note}. Check your {f} on the next try.", "Check your {f} on the next try: {note}."],
    "correction_none": ["Not quite yet. Watch the example once more and try again.",
                        "That one looked more like {looks}. Watch the example once more."],
    "explain": ["The {f} again: {note}. Pause the example at the frozen moment and match your hand to it before you sign."],
    "explain_none": ["Still not matching. Pause the example at its first moment and copy where the hand starts before you sign."],
    "stuck_none": ["This one is being stubborn, and that's normal. Pick one of the options below."],
    "praise_none": ["That one matched.", "There it is: that matched."],
    "stuck": ["The {f} is being stubborn, and that's normal for this one. Pick one of the options below.",
              "Still the {f}. Lots of learners get stuck right here; one of the options below may help."],
    "reminder": ["Watch the {f} again; you had it earlier."],
    "praise": ["Your {f} is right now. That was the hard part.", "{F} fixed."],
    "confirm": ["Right. Again for practice.", "That's it. One more."],
    "hint": ["Right. The {f} looked a little different, but that check is only an estimate."],
    "silence": [""],
    "milestone": ["Learned. It's now part of your stories.", "That one's yours now."],
}


# ---------- from the app's score to the coach's view of a try ----------

def try_from_score(score: dict) -> dict:
    """{verdict, looks_like, parts: {part: ok|miss|unsure}, notes: {part: text}, reliable: {part: bool}}"""
    params = score.get("parameters") or {}
    parts, notes, reliable = {}, {}, {}
    for name, key in (("handshape", "handshape"), ("location", "location"), ("palm", "orientation")):
        p = params.get(key) or {}
        m = p.get("match")
        parts[name] = "ok" if m is True else "miss" if m is False else "unsure"
        if p.get("why") and m is False:
            notes[name] = p["why"].rstrip(".")
        reliable[name] = bool(p.get("reliable", False))
    # specific CP findings sharpen the note for a part (e.g. "your index finger is more bent...")
    for f in score.get("cp_findings") or []:
        part = {"handshape": "handshape", "location": "location", "movement": "movement"}.get(f.get("part"))
        if part == "movement":
            parts["movement"] = "miss"
            notes.setdefault("movement", f.get("say", "").rstrip("."))
        elif part and parts.get(part) == "miss" and f.get("say"):
            notes[part] = f["say"].rstrip(".")
    parts.setdefault("movement", "ok")
    reliable["movement"] = False
    # the measured reason the try looked like ANOTHER sign (compare.confusion_cause, right part 98%): the
    # strongest evidence the app has, so it becomes the coach's focus (after a missed key detail)
    strong = None
    conf = score.get("confusion") or {}
    if conf.get("part") and conf.get("say"):
        strong = {"orientation": "palm"}.get(conf["part"], conf["part"])
        parts[strong], notes[strong], reliable[strong] = "miss", conf["say"].rstrip("."), True
    # the sign's own critical points: a RELIABLE one that's missed is said in its own words (and comes first);
    # the rest are listed for the learner as "worth a look", never stated as fact
    crit = score.get("critical_points") or []
    rel = [c for c in crit if c.get("reliable") and c.get("met") is not None]
    missed = [c for c in rel if c.get("met") is False]
    if missed:
        parts["critical"], notes["critical"], reliable["critical"] = "miss", missed[0]["say"].rstrip("."), True
    elif rel:
        parts["critical"], reliable["critical"] = "ok", True
    listed = [c for c in crit if c.get("listed")]
    # a place mistake from the strong reason gets a show-and-tell on the sign's place, even if that point isn't proven
    if strong == "location":
        near = next((c for c in crit if c.get("kind") == "near" and c.get("moment") is not None), None)
        if near and near not in listed:
            listed.append({**near, "say": conf["say"], "met": False, "reliable": False})
    # not right, yet nothing the app checks was flagged: say what WAS right and what the app can't check
    unexplained = None
    if score.get("overall_verdict") != "good" and not any(v == "miss" for v in parts.values()):
        mv = ((score.get("parameter_scores") or {}).get("movement") or {}).get("level")
        brows = next((c for c in crit if c.get("kind") == "brows" and c.get("met") is False), None)
        key_ok = next((c for c in crit if c.get("reliable") and c.get("met") is True), None)
        unexplained = {"key_ok": key_ok.get("say").rstrip(".").lower() if key_ok else None,
                       "movement_hint": mv in ("close", "needs_work"), "brows": brows.get("say").rstrip(".") if brows else None}
    return {"verdict": score.get("overall_verdict"), "looks_like": score.get("looks_like"), "strong": strong, "unexplained": unexplained,
            "parts": parts, "notes": notes, "reliable": reliable,
            "critical": [{k: c.get(k) for k in ("id", "kind", "met", "say", "reliable", "moment", "example_s", "part", "params", "detail", "value", "need", "toward")}
                         for c in listed]}


def certainty(d: Decision, current: dict | None) -> str:
    if not d.focus or not current:
        return "n/a"
    if d.streak >= 3:
        return "high"
    if d.streak == 2:
        return "medium"
    return "medium" if current.get("reliable", {}).get(d.focus) else "low"


# ---------- words ----------

def template(d: Decision, current: dict | None, n: int) -> str:
    f = d.focus or (d.fixed[0] if d.fixed else "")
    note = (current or {}).get("notes", {}).get(f, "") if f else ""
    if note[:1].isupper() and not note[:2].isupper():   # the checks write full sentences; fit them mid-sentence
        note = note[0].lower() + note[1:]
    kind = d.kind
    if kind in ("correction", "explain", "stuck") and not d.focus and (current or {}).get("unexplained") and not (current or {}).get("looks_like"):
        # close, but nothing the app checks was flagged: say what was right and what it can't check
        u = current["unexplained"]
        right = "The parts the app checks look right" + (f", including the key detail ({u['key_ok']})" if u.get("key_ok") else "")
        left = ["the movement" + (" (its path looked a little different, but that's only a hint)" if u.get("movement_hint") else "")]
        if u.get("brows"):
            left.append("your eyebrows (it looked like they weren't furrowed; WHO-type questions need that)" if "furrow" in u["brows"].lower()
                        else "your face (" + u["brows"].lower() + ")")
        msg = f"{'Close' if kind == 'correction' else 'Still close'}. {right}. What's left is probably {' or '.join(left)}. Tap Show me and compare that with the example."
    elif kind in ("explain", "stuck", "praise") and not d.focus and not d.fixed:
        opts = TEMPLATES[kind + "_none"]
        msg = opts[n % len(opts)]
    elif kind == "correction" and not d.focus:
        kind = "correction_none"
        looks = (current or {}).get("looks_like")
        opts = TEMPLATES[kind]
        msg = opts[1].format(looks=looks.upper()) if looks else opts[0]
    elif f == "critical" and kind in ("correction", "explain", "praise"):
        opts = TEMPLATES[kind + "_critical"]
        msg = opts[n % len(opts)].format(note=note)
        msg = msg[0].upper() + msg[1:]
    else:
        if kind == "correction" and d.focus and (current or {}).get("start_ok", {}).get(d.focus):
            kind = "correction_drift"
        elif kind == "correction" and certainty(d, current) == "low":
            kind = "correction_soft"
        opts = TEMPLATES[kind]
        msg = opts[n % len(opts)].format(f=LABEL.get(f, f), F=LABEL.get(f, f).capitalize(),
                                         note=note or f"the {LABEL.get(f, f)} didn't match the example")
    if d.kind in ("correction", "explain") and d.fixed:
        msg = f"{LABEL[d.fixed[0]].capitalize()} fixed. " + msg
    return msg


def key_detail_facts(current: dict | None) -> dict | None:
    """The key detail the coach talks about (the missed proven one, else the first proven one), with this
    session's earlier tries on it -- so the AI can say how far, which way, and whether it's getting closer."""
    crit = [c for c in (current or {}).get("critical") or [] if c.get("reliable")]
    if not crit:
        return None
    c = next((x for x in crit if x.get("met") is False), crit[0])
    hist = [h.get(c["id"]) for h in (current or {}).get("key_history") or [] if c["id"] in h]
    return {"what": c.get("say"), "right_this_try": c.get("met"), "measured": c.get("detail"),
            "earlier_tries_this_session": hist}


def ai_available() -> bool:
    return bool(settings.gemini_api_key)


async def ai_word(sign: str, d: Decision, current: dict | None, previous: dict | None, said: list[str],
                  try_number: int) -> str | None:
    """Gemini's wording of the decision, or None (the template stays). Never changes the topic."""
    if not ai_available():
        return None
    from services.story_service import MODELS, _gemini, reset_client
    from google.genai import types
    facts = {"sign": sign.upper(), "kind": d.kind, "focus_part": d.focus or "none", "just_fixed": d.fixed,
             "certainty": certainty(d, current), "focus_flagged_in_a_row": d.streak, "try_number": try_number,
             "this_try": {k: (current or {}).get(k) for k in ("parts", "notes", "looks_like")} if current else None,
             "right_at_start_position": sorted((current or {}).get("start_ok", {})) if current else [],
             "last_try": {k: previous.get(k) for k in ("parts", "notes")} if previous else None,
             "coach_said_recently": said[-3:],
             # the sign's own key detail: what the app measured on this try, and how it went before
             "key_detail": key_detail_facts(current),
             "nothing_flagged_but_not_right": (current or {}).get("unexplained"),
             "key_detail_last_session": (current or {}).get("key_history_last_session")}
    prompt = "Write the coach's next message.\n" + json.dumps(facts, indent=1)
    for model in [m.strip() for m in settings.gemini_model.split(",") if m.strip()] or MODELS:
        try:
            r = await asyncio.wait_for(asyncio.to_thread(
                _gemini().models.generate_content, model=model, contents=prompt,
                config=types.GenerateContentConfig(system_instruction=SYSTEM, response_mime_type="application/json",
                                                   max_output_tokens=1024, temperature=0.9)), timeout=AI_TIMEOUT_S)
            out = json.loads(r.text)
            if isinstance(out, list):
                out = next((x for x in out if isinstance(x, dict)), {})
            msg = out.get("message")
            if not isinstance(msg, str) or not msg.strip():
                continue
            if d.kind not in ("milestone",) and out.get("focus_part") != (d.focus or "none"):
                logger.info("coach: %s talked about %s, not %s -- template kept", model, out.get("focus_part"), d.focus)
                return None
            return msg.strip()
        except Exception as e:  # noqa: BLE001 -- busy / timeout / bad JSON: next model, then the template
            logger.info("coach: %s failed (%s)", model, type(e).__name__)
            if not isinstance(e, json.JSONDecodeError):
                reset_client()
    return None


def card(d: Decision, text: str, source: str, current: dict | None = None) -> dict:
    return {"kind": d.kind, "focus": d.focus, "fixed": d.fixed, "streak": d.streak, "options": d.options,
            "text": text, "source": source, "reason": d.reason,
            "parts": (current or {}).get("parts"), "reliable": (current or {}).get("reliable"),
            "critical": (current or {}).get("critical") or []}


TRUSTED_PARTS = TRUSTED
