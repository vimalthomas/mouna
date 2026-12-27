"""When the coach speaks, about what, and in which way -- plain rules, no AI.

Modelled on AgentCoach (CHI 2026): the feedback TYPE comes from the learner's
recent history on this sign; an LLM (or a template) only words it. Prototyped in the lab
(mouna-lab/lab/coach, the coach simulator) and promoted here.

Part statuses per attempt: "ok", "miss", or "unsure" (couldn't be measured).
In the app, right vs wrong is the overall verdict (the validated signal); the part
checks only say WHERE to look, and on their own they flag correct signing 12-32%
of the time (judgement benchmark). So a first flag is worded "worth a look", and
the coach only grows more confident when the same part is flagged on several
tries in a row. Movement is an estimate: one soft hint, never escalates.
"""
from dataclasses import dataclass, field

# priority order; "critical" = the sign's own key detail (mouna.coach.critical_points: ACCIDENT's fists meet,
# HELP's thumbs-up on a flat palm...), only when that point proved reliable on held-out signers
TRUSTED = ["critical", "handshape", "location", "palm"]
ESTIMATE = ["movement"]
PARTS = TRUSTED + ESTIMATE
LEARN_WINDOW, LEARN_NEED = 5, 3               # learned = right 3 of the last 5 tries
AI_CAP_PER_SIGN = 6                           # after this, templates only

# kinds the AI words (the moments that carry the conversation); the rest are templates
AI_KINDS = {"welcome", "correction", "explain", "stuck", "praise", "milestone"}


@dataclass
class Decision:
    kind: str                       # welcome | correction | explain | stuck | reminder | praise | confirm | hint | silence | milestone
    focus: str | None = None        # the one part this message is about
    fixed: list[str] = field(default_factory=list)   # parts fixed since the last try
    streak: int = 0                 # tries in a row the focus part has been missed
    options: list[str] = field(default_factory=list) # buttons under the message
    use_ai: bool = False
    reason: str = ""                # why (for the behind-the-scenes view and the study log)


def good(attempt: dict) -> bool:
    if attempt.get("verdict"):                # the app: the overall verdict decides
        return attempt["verdict"] == "good"
    return all(attempt["parts"].get(p) != "miss" for p in TRUSTED)


def learned(attempts: list[dict]) -> bool:
    return sum(good(a) for a in attempts[-LEARN_WINDOW:]) >= LEARN_NEED


def _focus(attempt: dict) -> str | None:
    # a missed key detail first, then the strong 'looks like another sign' reason, then the parts in order
    if attempt["parts"].get("critical") == "miss":
        return "critical"
    s = attempt.get("strong")
    if s and attempt["parts"].get(s) == "miss":
        return s
    return next((p for p in TRUSTED if attempt["parts"].get(p) == "miss"), None)


def _miss_streak(history: list[dict], part: str) -> int:
    """Tries in a row where this part was THE issue the coach talked about (the top miss);
    a part that was missed but not mentioned doesn't escalate."""
    n = 0
    for a in reversed(history):
        if _focus(a) != part:
            break
        n += 1
    return n


def _good_streak(history: list[dict]) -> int:
    n = 0
    for a in reversed(history):
        if not good(a):
            break
        n += 1
    return n


def opening(prior_issue: str | None, already_learned: bool) -> Decision | None:
    """Before the first try of a session: one line, only if there's history."""
    if prior_issue and not already_learned:
        return Decision("welcome", focus=prior_issue, use_ai=True,
                        reason=f"Back on this sign; last time '{prior_issue}' was the issue.")
    return None


def decide(history: list[dict], current: dict, *, prior_issue: str | None = None,
           already_learned: bool = False, ai_used: int = 0) -> Decision:
    """history: earlier tries on this sign in this session (oldest first); current: this try."""
    tries = history + [current]
    already_learned = already_learned or learned(history)   # learned earlier in this session too
    prev = history[-1] if history else None
    fixed = [p for p in TRUSTED if prev and prev["parts"].get(p) == "miss" and current["parts"].get(p) == "ok"]
    d: Decision

    if good(current):
        newly_learned = not already_learned and learned(tries) and not learned(history)
        if newly_learned:
            d = Decision("milestone", fixed=fixed, options=["Next sign", "One more for practice"],
                         reason=f"Right {sum(good(a) for a in tries[-LEARN_WINDOW:])} of the last {min(len(tries), LEARN_WINDOW)}: learned.")
        elif fixed:
            d = Decision("praise", focus=fixed[0], fixed=fixed, reason=f"'{fixed[0]}' was missed last try and is right now.")
        elif prev is not None and not good(prev):
            d = Decision("praise", reason="Wrong last try, right now: the sign matched.")
        elif not history and prior_issue and current["parts"].get(prior_issue) == "ok":
            d = Decision("praise", focus=prior_issue, fixed=[prior_issue], reason=f"Last session's issue '{prior_issue}' is right on the first try.")
        elif already_learned or _good_streak(tries) >= 3:
            d = Decision("silence", reason="Steady and right: no need to talk.")
        else:
            soft = next((p for p in ESTIMATE if current["parts"].get(p) == "miss"), None)
            hinted = soft and any(good(a) and a["parts"].get(soft) == "miss" for a in history)
            d = (Decision("hint", focus=soft, reason=f"Trusted parts right; '{soft}' differs but it's only an estimate.")
                 if soft and not hinted else Decision("confirm", reason="Right; keep going." + (" (Estimate hint already given.)" if hinted else "")))
    else:
        focus = _focus(current)              # None: not matched, but no single part stands out
        streak = _miss_streak(tries, focus)
        slipped = bool(focus) and any(a["parts"].get(focus) == "ok" for a in history) and any(a["parts"].get(focus) == "miss" for a in history)
        if streak >= 3:
            d = Decision("stuck", focus=focus, fixed=fixed, streak=streak,
                         options=["Watch it slowly", f"Practise just the {LABEL[focus]}" if focus else "Practise the start position", "Move on, come back later"],
                         reason=f"'{focus or 'the sign'}' missed {streak} tries in a row: offer a different way in.")
            if streak > 3:
                d.use_ai = False   # already offered; keep it short
        elif streak == 2:
            d = Decision("explain", focus=focus, fixed=fixed, streak=streak, options=["Try again", "Show me the moment"],
                         reason=f"'{focus or 'the sign'}' missed twice in a row: explain how to get it, not just what.")
        elif slipped:
            d = Decision("reminder", focus=focus, fixed=fixed, streak=streak, reason=f"'{focus}' was right before and slipped back.")
        else:
            d = Decision("correction", focus=focus, fixed=fixed, streak=streak, options=["Try again", "Show me the moment"],
                         reason=(f"New miss: '{focus}'." if focus else "Not matched, but no single part stands out"
                                 + (f" (looked like {current['looks_like']})." if current.get("looks_like") else "."))
                         + (f" Also fixed: {', '.join(fixed)}." if fixed else ""))

    if d.kind in AI_KINDS and not (d.kind == "stuck" and d.streak > 3):
        d.use_ai = ai_used < AI_CAP_PER_SIGN
        if not d.use_ai:
            d.reason += " (AI cap reached for this sign: template.)"
    return d


LABEL = {"critical": "key part of this sign", "handshape": "handshape", "location": "hand position", "palm": "palm direction", "movement": "movement"}
