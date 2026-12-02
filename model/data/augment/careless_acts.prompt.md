Use no tools. Reply with CSV text only, no commentary and no code fences.

Write 140 new, original training rows for a 7-label emotion classifier, labeled under the annotation guide below.

Target labels and counts (a row counts toward each of its labels):
- 45 rows labeled anger.
- 20 rows labeled joy.
- 15 rows labeled sadness.
- 10 rows labeled fear.
- 10 rows labeled disgust.
- 10 rows labeled surprise.
- 10 rows with two labels, chosen from anger;sadness, anger;disgust and anger;fear. Two labels only, never neutral in a pair.
- 20 rows labeled neutral.

Style:
- First person, a University of Michigan student describing something another person did: roommates, housemates, friends, teammates, lab and project partners, classmates, coworkers, club members, strangers on the street, riders, drivers and people in study rooms, libraries, dining halls, gyms, buses and stores.
- anger: the other person treats the writer's time, work, space or things as theirs to decide about, or brushes the writer off: committing them to things without asking, leaving them the cleanup or the dull jobs, moving, deleting or using their things, sharing their work or messages against their wishes, careless damage the person doesn't stop for, interrupting or talking over them, or going back on something they agreed to.
- Most anger rows are understated. Vary how it comes through, about one third each:
  - one mild, everyday anger word or phrase, using a wide range (irritated, annoyed, ticked off, over it, sick of, done with and the like) and never the same one more than twice in the file;
  - a short, flat consequence or what the writer did next (who was left doing the work, what they had to redo, what they said back), without naming the feeling;
  - the act alone carries it under the guide's situational rule, with no feeling words and no reaction.
- joy: the same kinds of acts done with care: someone asks first, offers to take the boring job, saves your spot, fixes or replaces what they bumped, credits your work, or waits for you. Use the same people, places and objects as the anger rows.
- sadness, fear, disgust and surprise: other people's acts that leave the writer lonely or let down, worried, grossed out, or caught off guard, in the same settings.
- Neutral rows are the same kinds of acts as plain logistics with no slight and no feeling (someone moves the chairs back after an event, a rider passes on the left, a partner shares the file as planned).
- Use the same kinds of people, places and objects across every label, including neutral, so that no person, place or object word belongs to one label.
- 1 to 3 sentences, about 12 to 30 words. Mostly normal sentence case, some casual lowercase.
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
