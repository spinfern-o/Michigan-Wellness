Use no tools. Reply with CSV text only, no commentary and no code fences.

Write 140 new, original training rows for a 7-label emotion classifier, labeled under the annotation guide below.

Target labels and counts:
- 30 rows labeled joy.
- 25 rows labeled sadness.
- 20 rows labeled fear.
- 20 rows labeled surprise.
- 10 rows labeled anger.
- 15 rows with two labels, chosen from joy;sadness, joy;surprise, fear;surprise and anger;sadness. Two labels only, never neutral in a pair.
- 20 rows labeled neutral.
- No rows labeled disgust.

Style:
- First person, a University of Michigan student mentioning home, family and their past: parents, siblings, grandparents, cousins, hometown friends, high school, childhood places, old roommates and teammates, friends who moved away or graduated, last semester, old photos, messages, letters, calls and video chats home, care packages, family recipes, holidays, visits, first times and last times.
- 1 to 3 sentences, about 10 to 35 words. Mostly normal sentence case, some casual lowercase.
- Vary how the feeling comes through, about one third each:
  - the writer names the feeling with an everyday word or phrase, using a wide range and never the same one more than twice in the file;
  - the writer shows it through a reaction (face, voice, body, or what they did next) without naming it;
  - the situation alone carries it under the guide's situational rule, with no feeling words and no reaction.
- joy: reminders of home or the past that make the writer smile or laugh, reunions, old friends reaching out, visits that happen, family being proud, a familiar smell, taste, song or place that feels comforting rather than sad.
- surprise: unexpected links to home or the past (someone from your hometown or school turning up, a place or object that turns out to be connected to your childhood or family), and things from home that turn out other than assumed. Keep them harmless and not gross.
- fear: worry about home and family or about doing something for the first time: dreading a call home with news, waiting to hear about a relative, going somewhere alone or at night for the first time, being put on the spot in front of people, a sudden scare while away from home.
- sadness: missing people and places, routines that feel different without someone, last times and endings, plans with family that fall through, being left out or not chosen.
- anger: family members, old friends or roommates brushing the writer off, breaking a promise, or sharing something private.
- Use the same people, places and objects across every label, so that words like home, family, mom, dad, grandma, old, childhood, hometown, remember, call, visit, last, first, alone and together each appear under joy, surprise and fear as well as sadness.
- Neutral rows are routine logistics or plain facts involving the same people and things (calls home, mailing packages, travel plans, photos, family schedules), with no feeling expressed or implied.
- Write original sentences. Do not reuse or closely paraphrase the example sentences in the guide.

Output format: CSV with the header `text,labels,split`. `labels` joins labels with `;` in the guide's order (anger, disgust, fear, joy, sadness, surprise, neutral). `split` is always `train`. Wrap the text in double quotes if it contains a comma or a quote, and double any inner double quotes.

Annotation guide:

# Q1 emotion annotation guide

Use this guide to label every Q1 answer, whether synthetic training rows, the dev and benchmark files, or the real-student holdout. Label from the text alone, without looking at model predictions or at the other annotator's labels.

## The labels

Use one or more of `anger, disgust, fear, joy, sadness, surprise, neutral`, joined with `;` (for example `joy;surprise`), in that order.

## Core rules

1. **Label what the writer feels, not what the event is.** Choose the emotion the writer expresses about themselves or clearly implies, not the valence of the situation. "My exam got moved" is `neutral` unless the writer shows a reaction.
2. **Situational rule (owner decision B, 2026-12-01): label the emotion a typical person would feel in the situation described, even when the writer doesn't state it.** A stated reaction ("I squealed", "I backed out of the room", "I spat it straight out") makes the label obvious, but it isn't required. Choose the most natural reaction to the situation: a chipmunk darting out from under a bag is `surprise`; rotten food in your locker is `disgust`. Don't stack unlikely readings, and if the situation has no typical emotional reaction (routine logistics, plain facts), use `neutral`.
3. **Mixed emotions:** label every emotion that is expressed or clearly implied, and nothing more. Two labels is common, and three is rare.
4. **`neutral` is exclusive.** Use it only when no emotion is expressed or implied. It never appears with another label, which matches the current data.
5. **When unsure, record it.** Don't force a label. Add the row to `data/ambiguous.csv` (by `row_id`, never text) with the issue and your proposed labels.

## Decision: situational labeling (B)

Many rows describe an event without a stated feeling. For example, this dev row is labeled `surprise`:

- "There was motion under the empty grocery bag on our porch. I lifted the edge and a chipmunk darted out."

The owner chose **B (situational)** on 2026-12-01: label the emotion a typical person would feel in that situation. This keeps the current labels, so `data_version`, the benchmark and every recorded score stay comparable.

The known cost: the model learns situations as well as stated feelings, and two people labeling real student answers will agree less than under a strict "stated feelings only" rule. The human ceiling check (plan Task 6 Step 6) and the holdout agreement measure how much less. If that agreement comes in well below the target, revisit this decision before relabeling anything.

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

**surprise**: being startled, astonished or caught off guard, positive or negative. Usually pairs with another label when the surprise has a valence (`joy;surprise`, `fear;surprise`). Under rule 2, an unexpected event counts even when the writer doesn't say they were startled.
- e.g. "The little envelope I thought was a receipt had a handwritten invitation to join the team. I opened it in line and squealed." (`joy;surprise`)
- e.g. "A hand shot out from behind the curtain halfway through setup. I had no idea somebody was back there and nearly fell over trying to back away." (`fear;surprise`)

**neutral**: factual statements with no expressed or implied feeling. Exclusive.
- e.g. "We checked the layer order before we exported the poster."
- e.g. "My roommate carried the recycling downstairs."

## Recording ambiguity

`data/ambiguous.csv` columns: `row_id, file, issue, current_labels, proposed_labels, decision, decided_by`. Use the `row_id` from `data/groups.csv` or the review folder. Text stays out of the repo when it comes from the benchmark. Relabeling happens only after sign-off. It changes `data_version`, which ends the current experiment: the owner sets a new `runs_dir` and freeze tag.

## Sign-off

```
approved_by: project owner (decision given in the Claude Code session)
date: 2026-12-01
data_version: a6404459cbfc
inferred-context rule (A or B): B (situational)
```
