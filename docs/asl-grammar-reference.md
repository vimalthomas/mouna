# ASL Grammar Reference for Practice-Sentence Generation

**Purpose:** A practical, sourced reference for generating short American Sign Language (ASL) practice sentences in ASL gloss, so the app "educates right." Written for the engineers/prompt authors building the sentence generator, not for linguists.

**Scope and honesty note:** ASL is a full natural language with its own grammar, not "English on the hands." This document distills reputable sources (Gallaudet/BU/academic linguistics, Lifeprint/Bill Vicars, ASL syntax literature). Where sources disagree or a rule is a teaching simplification rather than settled linguistics, that is flagged inline as **[contested]** or **[simplification]**. Do not treat any single rule here as absolute; several are tendencies, not laws.

**The single most important caveat:** ASL gloss is an impoverished, lossy transcription. It writes the manual signs in CAPITAL LETTERS but cannot capture the grammar that lives on the face and body (eyebrows, head tilt, mouth, eye gaze, use of space). A gloss that is "correct" on paper can still be ungrammatical or meaningless without its non-manual markers. Treat generated gloss as a vocabulary/word-order exercise, never as "the full sentence." See §8.

---

## 1. Core sentence structure: ASL vs. English

### 1.1 Basic word order
- ASL's basic, unmarked word order for transitive clauses is **Subject-Verb-Object (SVO)**, the same core order as English. This is the standard finding in the syntax literature (Fischer 1975; Liddell 1980; Neidle et al. 2000) and is stated on Lifeprint. Example: `ME LOVE YOU`, `GIRL THROW BALL`.
- **Do not teach learners that ASL is "object-first" or "backwards English."** That is a common myth. SVO is the default.

### 1.2 Topic-comment
- ASL very commonly packages a sentence as **TOPIC + COMMENT**: establish what you're talking about, then say something about it.
- **[contested / terminology]** Bill Vicars (Lifeprint) treats "topic-comment" as an *umbrella term*: in an SVO sentence the subject is the default topic, so SVO sentences are also topic-comment. Under this view, "topicalization" (fronting the object) is a *sub-type* of topic-comment, not an alternative to it. Much of the academic literature uses the terms more narrowly (topic = a specifically fronted, non-manually marked constituent). The practical takeaway is the same regardless of terminology: **put the thing being talked about first, then the comment.**
- A **topicalized** sentence fronts the object and marks it with **raised eyebrows + a slight head tilt + a short pause** (a prosodic break), then gives subject-verb. Written: `BALL`, (brow raise) `GIRL THROW` = "The ball, the girl threw (it)." This yields the **O,SV** (and O,VS) orders that people call "OSV." OSV is *derived by topicalization*, not a separate base order.

### 1.3 When each order is used
- **SVO:** the default, especially once context is already established, and especially for "reversible" sentences where either noun could plausibly be the actor (e.g., CAT/DOG CHASE), because here word order carries who-did-what-to-whom.
- **Topicalization (fronted object):** used to foreground/contrast a known referent, or in lower-context situations to set the scene first. Requires the non-manual topic marking; without it, a fronted object is just ambiguous.
- **[nuance]** Vicars notes topic-comment is used most in **low-context** situations (to establish/confirm context); once context is set, signers rely more on plain SVO. Isolated, context-free SVO declaratives are sometimes judged unnatural by signers (Petronio & Lillo-Martin 1997) — a reason the app should prefer concrete, self-contained practice items.

### 1.4 Time-sequencing
- ASL tends to **set the time frame at the start of the clause**, and to order clauses in the sequence events actually happen (time-sequenced / chronological ordering). Common teaching template: **TIME + TOPIC + COMMENT** (e.g., `YESTERDAY ME WASH CAR`).
- This is a strong tendency, not an ironclad rule — see §3 for the important correction about "time signs ALWAYS come first."

### 1.5 Other order facts
- **Noun-adjective order** is common for descriptive signs (`CAR RED`, `HOUSE BIG`) rather than English's adjective-noun — though both orders occur and this varies. **[simplification/variable]**
- Numbers/quantifiers and some adjectives can precede the noun. Don't over-generalize a single adjective rule.

---

## 2. What ASL omits that English has

ASL does **not** sign these English function words/markings. The generator must drop them:

- **Copula "to be" (is/am/are/was/were/be/been):** never signed. `I AM A TEACHER` → `ME TEACHER`. Linking "is/are" is carried by juxtaposition (and often an affirmative head nod). ASL may use separate signs like `TRUE`, `HAVE`, or `SAME` where English happens to use "be," but these are different words, not the copula.
- **Articles (a / an / the):** omitted. `THE DOG` → `DOG`.
- **Some prepositions:** many spatial relationships are shown by *placing signs in space* / classifiers rather than a preposition word. English `ON`, `IN`, `AT`, `TO` are frequently not signed as separate words. (Some prepositions do exist as signs and are used; this is "often omitted," not "never signed.") **[nuance]**
- **Plural -s:** nouns are not inflected with a plural ending. Plurality is shown by other means: a number sign, a quantifier (`MANY`, `SEVERAL`, `FEW`), reduplication (repeating the sign/`+`), or classifiers. `THREE BOOKS` → `BOOK THREE` or `THREE BOOK`.
- **Verb conjugation / tense endings:** verbs are not inflected for tense (no -ed, no -s third person, no "goes/went" change). The *sign* stays the same; time is handled separately (§3).
- **English auxiliaries** (do/does/did as question or emphasis helpers) are not signed as such.

**Important:** "omits" ≠ "simpler." ASL replaces these with other grammatical machinery (space, non-manuals, classifiers, aspect). It is not a reduced form of English.

---

## 3. Tense and time (how time is shown without verb inflection)

- ASL has **no obligatory tense inflection.** A bare sentence (`ME EAT`) is time-neutral and is interpreted from context.
- **Time is set with a time sign/adverb**, typically **early in the clause** (often clause-initial): `YESTERDAY`, `TOMORROW`, `NOW`, `LAST-WEEK`, `FINISH`-context, `MORNING`, etc. Once a time frame is established, it governs following clauses until changed; you don't re-mark every sentence. Example: `YESTERDAY ME PAINT CAR RED`.
- Some linguists (Neidle et al. 2000) identify a small set of **tense/aspect markers** occupying a fixed syntactic slot, so "no tense at all" is a slight oversimplification — but there is no English-style obligatory tense suffix on the verb. **[nuance]**

### FINISH — handle carefully
`FINISH` is primarily an **aspect** marker (completive/perfective: "already," "done," "have done"), **not** an English past-tense marker.
- **Pre-verbal `FINISH`** = perfect/completive ("have/has done"): `ME FINISH EAT` = "I have (already) eaten."
- **Clause-final `FINISH`** = emphatic completion ("...done!"): `ME EAT FINISH`.
- Because a time sign like `YESTERDAY` already sets past time, **`FINISH` is usually unnecessary as a "past" marker** and adding it changes the meaning toward emphasis/completion. Rathmann (2005) analyzes clause-final FINISH as **perfective**, distinct from past (which is usually pragmatically implied, not marked). **[cross-verified across Lifeprint + academic]**
- **Correction to the common app rule "FINISH after a verb = past tense": this is WRONG/misleading.** FINISH marks completed *aspect*, not tense; the past reading often comes from a time adverb or context, and clause-final FINISH leans emphatic/completive. Don't auto-append FINISH to make a sentence "past."

---

## 4. Questions

Questions in ASL are built largely with **non-manual markers (facial/head grammar)**, and ASL generally does **not** reorder words the way English does (no "do"-support, no subject-aux inversion).

### 4.1 Yes/No questions
- Marked by **raised eyebrows**, often with a **head/chin tilt forward**, held over the question, and eye contact. Word order typically stays as the statement. `YOU HUNGRY` + (brow raise, head forward) = "Are you hungry?"
- Gloss convention: write the non-manual as a scoped marker, e.g. `[y/n-q: YOU HUNGRY]` or a `q` / `whq` line above the signs.
- **Without the raised-brow non-manual, a yes/no question is just a statement.** This is the clearest illustration of why gloss alone is incomplete.

### 4.2 WH-questions (who/what/where/when/why/how/which)
- Marked by **lowered/furrowed eyebrows**, often a slight head tilt/forward lean and sometimes a head shake, held over the WH-phrase.
- **Placement of the WH-sign: variable, and "at the end" is an oversimplification.** Attested options include WH-sign **at the end** (`YOU NAME WHAT` / `NAME YOU WHAT`), at the **beginning**, or **doubled at both ends** (`WHAT YOU WANT WHAT`). End or doubled positions are very common in the literature and teaching, but initial WH also occurs. The *reliable* feature is the **furrowed-brow non-manual over the question**, not a fixed slot. **[contested placement; robust non-manual]**
- Practical rule for the generator: prefer **WH-sign at the end** (most broadly taught and accepted), e.g. `YOUR NAME WHAT`, and always pair it with a note that the brows lower. Don't claim end-placement is the only correct option.

---

## 5. Negation

- ASL negates with a combination of **manual negative signs** (`NOT`, `NO`, `NONE`, `NEVER`, `CAN'T`, `DON'T-WANT`) **and/or** a **negative headshake** non-manual, which spreads over the negated part of the clause (the verb phrase).
- Typical pattern: the negator comes **before the verb/predicate it negates**, and the **headshake co-occurs** with the negated material. `ME NOT LIKE COFFEE` (+ headshake over "NOT LIKE COFFEE") = "I don't like coffee."
- **[nuance]** Linguistically, a plain headshake alone can negate a clause (no manual NOT required), and manual NOT can appear with or without the headshake; the two can co-occur (negative concord). Exact start/end of the headshake's spread is studied as a tendency, not a fixed rule (Veinberg & Wilbur 1990; Fleckenstein & Yoon).
- Gloss convention: `[neg: ME LIKE COFFEE]` with a `neg` line, or write `ME NOT LIKE COFFEE` and note the headshake. For a short practice item, `NOT` before the verb plus "(headshake)" is a safe, teachable form.

---

## 6. Pronouns, indexing/pointing, possessives

- ASL pronouns are made by **pointing (indexing, glossed `IX` or `PRO`)** with the index finger to a location in space:
  - `IX-1` / `PRO-1` / `ME` = I/me (point to self)
  - `IX-2` / `YOU` = you (point to addressee)
  - `IX-3` / `HE`/`SHE`/`IT` = third person (point to a person present, or to an established locus in space). **ASL third-person pronouns are not gendered** — the same point covers he/she/it; gloss as `IX-3` or `HE/SHE`.
- **No subject vs. object case:** the same pointing form serves "I" and "me," "he" and "him." Don't generate `HIM`/`HER`/`THEM` as distinct object forms.
- **Referent setup:** you point a non-present person to an empty spot in space (set up a *locus*), then re-point to that same spot to refer back. This spatial reference is central ASL grammar and cannot be shown in flat gloss beyond `IX-a`, `IX-b` tags.
- **Possessives** use a **flat "B" hand (open palm toward the referent)** rather than the index point: `POSS-1`/`MY`, `POSS-2`/`YOUR`, `POSS-3`/`HIS`/`HER`. Gloss `MY NAME`, not "name of me."
- **Plural pronouns** (`WE`, `YOU-ALL`, `THEY`) are made with sweeping/arc movements; gloss as `WE`, `THEY`, etc.

---

## 7. Classifiers and directional/agreement verbs (brief — hard to gloss)

These are core ASL grammar but **do not reduce to clean gloss**; keep them out of simple generated practice sentences, or flag them explicitly.

- **Directional / agreement (indicating) verbs** move through space to show subject and object. `GIVE`, `HELP`, `ASK`, `SHOW`, `LOOK-AT` inflect by direction: `ME-GIVE-YOU` vs `YOU-GIVE-ME` is shown by movement, not by separate pronoun signs. Gloss uses loci: `1-GIVE-2`, `3a-HELP-3b`. Because the pronouns are baked into the verb's movement, **word order looks "freer"** for these verbs. **[contested]** Not all verbs do this: **plain verbs** (`LOVE`, `LIKE`, `EAT`, `WANT`) cannot show agreement by movement, so they rely on word order. (Padden 1988's three classes: plain, agreement, spatial; the uniformity of "agreement" is debated — Liddell 2000, Janzen.)
- **Classifiers (`CL`)** are handshapes that stand for a class of referent (vehicle, person, flat object, etc.) and show its location, movement, shape, or handling. Glossed like `CL:3 "car-drives-up-hill"` or `CL:B`. They are productive, spatial, and essentially impossible to represent as a word string.

**Guidance for the app:** generate practice sentences from **plain verbs and concrete nouns** so word order is meaningful and the gloss is honest. Avoid building short auto-generated items around directional verbs or classifiers unless you can also present video/non-manual guidance.

---

## 8. Non-manual markers (facial grammar) — why gloss alone is incomplete

Non-manual markers (NMMs) are grammatical signals made with the **eyebrows, eye gaze, head position/tilt, shoulders, and mouth**. They are not "emotion" or "emphasis decoration"; they are **required grammar**. Key ones:
- **Raised brows** = topic marker, yes/no question, conditionals.
- **Furrowed/lowered brows** = WH-question.
- **Head shake** = negation.
- **Head nod** = affirmation / assertion (often does the work of the missing copula).
- **Mouth morphemes** (e.g., "cha," "mm," "th") modify size, manner, carelessness, etc.

Because the same manual string can be a statement, a yes/no question, or a negation depending only on the face, **gloss is inherently incomplete**. The app must:
1. Treat generated gloss as the manual skeleton only.
2. Always annotate the required NMM for questions/negation/topics (e.g., a `q`, `neg`, `t` line or an inline note like "(brows up)").
3. Tell learners explicitly that the face carries grammar — never imply the capitalized words are "the whole sign."

---

## 9. Common English→ASL gloss mistakes (before / after)

Format: **English** → `ASL GLOSS` — *note*. Non-manuals shown in (parentheses).

1. "I am a student." → `ME STUDENT` — *drop the copula "am" and article "a."*
2. "The dog is black." → `DOG BLACK` — *no "is," no "the"; noun then adjective; (affirmative head nod).* 
3. "Do you want coffee?" → `(y/n brows↑) YOU WANT COFFEE` — *no "do"; question made by raised brows, not word reorder.*
4. "What is your name?" → `(wh brows↓) YOUR NAME WHAT` — *no "is"; WH-sign at end; furrowed brows over the question.*
5. "I don't like fish." → `(headshake) ME NOT LIKE FISH` — *negator before the verb + negative headshake; no "do."*
6. "I went to the store yesterday." → `YESTERDAY ME GO STORE` — *time first; no past-tense inflection on GO; no "the"; "to" absorbed.*
7. "There are three books on the table." → `TABLE, BOOK THREE` — *no "there are," no plural -s, no "on"; set the location/topic (table) first; number after noun.* **[spatial/classifier version would differ]**
8. "She is my teacher." → `IX-3 MY TEACHER` (+head nod) — *point for "she" (ungendered), possessive "my" with flat hand, no "is."*
9. "The ball was thrown by the boy." → `(t) BALL, BOY THROW` — *topicalize the object with raised-brow topic marker; no passive construction/"was...by."*
10. "Are you finished eating?" → `(y/n brows↑) YOU FINISH EAT` — *FINISH = completive aspect here, not a "-ed" ending; brows up for the y/n question.*
11. "I will study tomorrow." → `TOMORROW ME STUDY` — *future shown by the time sign "tomorrow," not by "will"; verb uninflected.*
12. "He gave the book to me." → `3-GIVE-1 BOOK` or `IX-3 BOOK 1-GIVE... ` — *GIVE is directional: subject/object are shown by the verb's movement, so separate pronoun signs may be unnecessary; no "the," no "to."* **[directional — show video/NMM]**

---

## 10. Practical rule list for the LLM generator

Goal: produce **one short ASL-gloss practice item (1–2 clauses, ~2–5 signs each)** from a small supplied vocabulary.

### MUST do
1. Output signs in **CAPITAL LETTERS**, space-separated, in sign order (not English order).
2. Use **SVO** as the default order for transitive clauses; use **noun-before-adjective** for descriptions.
3. If a time is involved, put the **time sign first** (`YESTERDAY ME EAT`).
4. **Omit:** articles (a/an/the), copula (is/am/are/was/were/be), plural -s, "do/does/did," and English tense endings. Keep verbs in their base sign form.
5. Mark **tense via a time sign** or leave time-neutral — never inflect the verb.
6. For **yes/no questions**, keep statement order and annotate `(brows↑)` or a `q:` scope. For **WH-questions**, prefer the WH-sign **at the end** and annotate `(brows↓)`.
7. For **negation**, put the negator (`NOT`/`NO`/`NEVER`) before the verb and annotate `(headshake)`.
8. Use **pointing pronouns** (`ME`, `YOU`, `IX-3`) and flat-hand possessives (`MY`, `YOUR`); third person is **ungendered**.
9. **Always attach the required non-manual note** for any question, negation, or topicalized sentence. State that the face carries grammar.
10. Keep it **concrete, short, and self-contained** (a scene a learner can picture), using only the supplied vocabulary.

### MUST NOT do
1. Do **not** keep English function words (the/a/is/are/to/do) in the gloss.
2. Do **not** inflect verbs for tense/number (no WENT, no EATS, no -ED/-ING on the gloss word).
3. Do **not** append `FINISH` to mean "past tense." Use `FINISH` only for completed/perfective aspect, and only when that meaning is intended.
4. Do **not** add pluralizing `-s`; use a number or quantifier instead.
5. Do **not** reorder a question with English "do-support" or aux-inversion; questions are made on the **face**.
6. Do **not** generate directional-verb or classifier-heavy sentences as plain gloss without a video/NMM caveat (they can't be shown honestly in words). Prefer **plain verbs** (EAT, LIKE, WANT, LOVE, STUDY, PLAY).
7. Do **not** present the capitalized gloss as "the complete sentence" — it is the manual skeleton only.
8. Do **not** invent signs/rules. If the vocabulary can't form a natural short sentence, pick a simpler combination rather than forcing one.
9. Do **not** output gendered object pronouns (HIM/HER/THEM as distinct case forms).
10. Do **not** generate nonsensical, culturally odd, or inadvertently offensive combinations (see §11).

### A safe generation recipe
`[optional TIME] + SUBJECT + VERB + OBJECT` (+ optional `ADJECTIVE` after its noun), with:
- questions → add brow non-manual + (for WH) end-placed WH-sign;
- negation → add `NOT` before verb + headshake note.
Then output: **gloss line**, a **1-line English meaning**, and a **required-non-manual note**.

---

## 11. Respect and appropriateness

- **ASL is a real, complete language and a cornerstone of Deaf culture and identity.** Present it that way. Do not frame it as "gestures," "mime," "broken English," "English shorthand," or "simpler than English."
- **Gloss is a learning aid, not the language.** Make clear that fluent ASL lives in the hands, face, and body in space, and that the capitalized words are only a transcription convenience.
- **Avoid trivializing or infantilizing content.** Even for beginners, generate sentences that are meaningful and respectful, not baby-talk or joke strings.
- **Avoid nonsensical or inadvertently offensive combinations.** Random vocabulary mixing can produce items that are confusing, absurd, or that touch on disability, bodies, or identity in careless ways. Keep practice sentences ordinary, concrete, and neutral (everyday actions, objects, food, family, weather, school). When in doubt, choose the plainer, kinder sentence.
- **Don't overstate certainty.** ASL has **regional and generational variation**, and sign choices/orders differ across signers and communities. Where the app teaches a rule, present it as "a common way," not "the only correct way," especially for WH-placement, adjective order, and topicalization.
- **Defer to Deaf expertise.** This reference is for generating *practice scaffolding*; it is not a substitute for Deaf teachers, native-signer video, and community norms. Point learners toward those.

---

## Sources

Reputable sources actually consulted for this document (verified across multiple where possible; teaching sites cross-checked against academic sources):

**Lifeprint / ASL University (Bill Vicars):**
- Sentence structure / syntax: https://www.lifeprint.com/asl101/pages-layout/syntax.htm
- Topic/Comment: https://www.lifeprint.com/asl101/topics/topic-comment.htm
- Grammar (topic-comment, time-topic-comment): https://www.lifeprint.com/asl101/topics/grammar5.htm
- Tense/time and FINISH ("yesterday I paint my car red"): https://lifeprint.com/asl101/topics/grammar14.htm
- FINISH (completive/perfect vs past): https://lifeprint.com/asl101/pages-signs/f/finish.htm
- Indexing / pointing (IX): https://lifeprint.com/asl101/pages-signs/i/indexing.htm and https://lifeprint.com/asl101/pages-layout/indexing.htm
- Glossing conventions (CAPS, IX, CL, #, fs, NMM scope): https://lifeprint.com/asl101/topics/gloss.htm

**University / academic / linguistics:**
- UT Austin ASL course — personal pronouns (no subject/object case): https://laits.utexas.edu/aslonline1/unit1/Personal-Pronouns
- Georgetown HSLDB — gloss symbol/alphabet key (DET, pl, CL markers): https://hsldb.georgetown.edu/symbols/gloss-alphabet.html
- Boston University ASL Linguistic Research Project — non-manual markers (wh-, y/n): https://www.bu.edu/asllrp/av/NM and report https://www.bu.edu/asllrp/rpt14/asllrpr14.pdf
- Pavey, "A preliminary RRG account of functional positions in ASL" (SVO base, topicalization, O,SV/OV,S): https://rrg.caset.buffalo.edu/rrg/RRG09/PAVEY%20A%20preliminary%20RRG%20account%20of%20functional%20positions%20in%20ASL.pdf
- Miles et al. 2024 (argument ordering / SVO, plain vs agreement verbs): https://mayberrylab.ucsd.edu/papers/Miles%20et%20al%202024%20JCL.pdf
- UPenn Ling notes — topicalization (RAIN TOMORROW, GAME CANCEL): https://ling.upenn.edu/~beatrice/247/notes-topicalization.html
- UPenn non-manual behaviors handout (questions, negation): https://ling.upenn.edu/courses/Fall_1997/ling001/nmbk96.pdf
- Rathmann (UT Austin diss.) — FINISH as perfective aspect vs past/perfect: https://repositories.lib.utexas.edu/bitstream/handle/2152/2285/rathmannd05748.pdf
- Purdue diss. — WH-questions, brow lowering as the core marker: https://docs.lib.purdue.edu/dissertations/AAI1479959
- UT Arlington — quantitative raised vs lowered brows in questions: https://uta-ir.tdl.org/uta-ir/handle/10106/986
- Fleckenstein & Yoon — negation, external/internal + headshake: https://www.uni-goettingen.de/de/document/download/efd9e01348354b20d2e2708548b81d36.pdf
- Corder (Swarthmore thesis) — verb classes / directionality: https://www.swarthmore.edu/sites/default/files/assets/documents/linguistics/2003_corder_julie.pdf
- Directionality/agreement review (PMC): https://pmc.ncbi.nlm.nih.gov/articles/PMC3595197
- Cambridge/academic overview on ASL argument order & first-language acquisition: https://resolve.cambridge.org/core/services/aop-cambridge-core/content/view/4ECF79C854D6A09EFB57A901B82792DB/S0305000924000400a.pdf

**Reference/general (used for cross-checking only, lower authority):**
- Wikipedia, "American Sign Language grammar": https://en.wikipedia.org/wiki/American_Sign_Language_grammar
- Signing Savvy — glossing and conventions: https://www.signingsavvy.com/article/112/ASL+Glossing+and+Conventions

**Flags on reliability:** The topic-comment "umbrella" framing is Vicars' pedagogical position and not universal in the academic literature. WH-sign placement (end / both ends / initial) is genuinely variable across sources; the stable fact is the furrowed-brow non-manual. The exact spread of the negative headshake is reported as a tendency, not a fixed boundary. "FINISH = past" is a widespread folk rule that the sources do **not** support (it is aspect, not tense). ASL has real regional/generational variation; present rules as common practice, not law.
