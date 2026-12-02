# Q1 emotion annotation guide (DRAFT, needs owner sign-off)

Use this guide to label every Q1 answer, whether synthetic training rows, the dev and benchmark files, or the real-student holdout. Label from the text alone, without looking at model predictions or at the other annotator's labels.

## The labels

Use one or more of `anger, disgust, fear, joy, sadness, surprise, neutral`, joined with `;` (for example `joy;surprise`), in that order.

## Core rules

1. **Label what the writer feels, not what the event is.** Choose the emotion the writer expresses about themselves or clearly implies, not the valence of the situation. "My exam got moved" is `neutral` unless the writer shows a reaction.
2. **"Clearly implies" means a typical reader would say the writer felt it, without guessing.** A reaction described in actions counts, such as "I backed out of the room", "I squealed" or "I spat it straight out". An event a reader merely finds surprising, gross or sad does not count when the writer gives no sign of reacting.
3. **Mixed emotions:** label every emotion that is expressed or clearly implied, and nothing more. Two labels is common, and three is rare.
4. **`neutral` is exclusive.** Use it only when no emotion is expressed or implied. It never appears with another label, which matches the current data.
5. **When unsure, record it.** Don't force a label. Add the row to `data/ambiguous.csv` (by `row_id`, never text) with the issue and your proposed labels.

## Owner decision needed: inferred-from-context rows

The current data often labels the event, not a stated feeling. For example, in `data/umich_emotion_dev.csv` these are labeled `surprise`:

- "There was motion under the empty grocery bag on our porch. I lifted the edge and a chipmunk darted out."
- "I brought what I thought was a blank notebook to lecture and opened it to notes my sister wrote in middle school."

The audit found explicit cue words in none of the 24 benchmark `surprise` rows and none of the 20 `disgust` rows. Choose one rule and record it in the sign-off block:

- **A. Strict (rule 2 as written):** relabel rows with no sign of reaction. This is closer to what a student's short answer can support, but it changes `data_version` and the benchmark, so earlier scores are no longer comparable.
- **B. Situational:** label the emotion a typical person would feel in that situation. This keeps the current labels. Models then learn situations rather than feelings, and human agreement on real student answers will be lower.

Recommendation: decide A or B after the human-ceiling check (plan Task 6 Step 6). If two people labeling blind under rule A disagree with the current labels on many rows, the 0.85 target is measuring label conventions, not model quality.

## Per-label definitions

Examples come from `data/umich_emotion_dev.csv`, never from the benchmark.

**anger**: irritation, frustration or resentment at someone or something, often a perceived wrong.
- Include: being fed up, furious, "I haven't been this mad in a while".
- Exclude: disappointment with no blame (→ `sadness`), revulsion (→ `disgust`).
- e.g. "For the third week my housemate took calls right outside my bedroom after midnight. I haven't been this mad in a while."
- e.g. "They sent me the page that wouldn't load for the third time. I was fed up with repeating the same registration question."

**disgust**: physical or moral revulsion at something gross, dirty or vile.
- Include: gagging, recoiling, "it smelled like something died".
- Exclude: anger at a person's behavior with no revulsion (→ `anger`).
- e.g. "There was a drowned bug in the coffee I'd carried across the Diag. I could feel it against my lip."
- e.g. "I spilled a shake into my bike glove a week ago. This morning it smelled like something died in there."

**fear**: worry, anxiety, dread or alarm about something that might happen.
- Include: being nervous, scared, unable to make yourself do something, backing away.
- Exclude: sadness about something that already happened.
- e.g. "I have never walked across that bridge on North Campus at night and I don't think I can make myself do it alone."
- e.g. "The apartment ceiling started dripping over the old light fixture. I backed out of the room because I was afraid to touch the switch."

**joy**: happiness, pride, relief, contentment or delight.
- Include: savoring a moment, celebrating, "the nicest five minutes of my day".
- Exclude: politeness with no feeling ("thanks, that's fine" → `neutral`).
- e.g. "My lab partner brought a little cake because we'd finally finished collecting data. We ate it with coffee stirrers."
- e.g. "Watching snow fill in the footprints through the Diag was the nicest five minutes of my whole day."

**sadness**: loss, loneliness, grief, missing someone, disappointment.
- Include: crying, missing people, feeling empty.
- Exclude: fear about the future (→ `fear`).
- e.g. "i have people to sit with now but sometimes i still miss the friends i figured i'd grow up with"
- e.g. "I made the soup my grandma used to make when I was sick. It tasted right and that made me cry harder."

**surprise**: being startled, astonished or caught off guard, positive or negative. Usually pairs with another label when the surprise has a valence (`joy;surprise`, `fear;surprise`). Use it only under the rule chosen in the owner-decision section above.
- e.g. "The little envelope I thought was a receipt had a handwritten invitation to join the team. I opened it in line and squealed." (`joy;surprise`)
- e.g. "A hand shot out from behind the curtain halfway through setup. I had no idea somebody was back there and nearly fell over trying to back away." (`fear;surprise`)

**neutral**: factual statements with no expressed or implied feeling. Exclusive.
- e.g. "We checked the layer order before we exported the poster."
- e.g. "My roommate carried the recycling downstairs."

## Recording ambiguity

`data/ambiguous.csv` columns: `row_id, file, issue, current_labels, proposed_labels, decision, decided_by`. Use the `row_id` from `data/groups.csv` or the review folder. Text stays out of the repo when it comes from the benchmark. Relabeling happens only after sign-off. It changes `data_version`, which ends the current experiment: the owner sets a new `runs_dir` and freeze tag.

## Sign-off

```
approved_by:
date:
data_version: a6404459cbfc
inferred-context rule (A or B):
```
