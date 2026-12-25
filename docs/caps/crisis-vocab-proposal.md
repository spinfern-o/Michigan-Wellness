# Crisis model vocabulary: proposed slang additions (for CAPS approval)

**Status:** approved by CAPS (relayed by the project owner, 2026-12-22). No model has been changed yet; these decisions apply to the next crisis retrain.

**CAPS decisions:**
- The proposed word list is approved as written.
- Emoji: map 💀 → `skull` and 🔫 → `gun` before the crisis model reads the text. 😭 is **not** mapped.
- Spelling tricks ("k!ll myself", "s*icide") stay with the quiz's keyword list. The model does not try to recover them.

## What this is

The crisis model can only "see" words in its vocabulary. Any word outside it reaches the model as one shared "unknown" token, so the model cannot learn anything about it. Today's vocabulary (13,582 words) was built from general Reddit and seed text, and it is missing most self-harm slang. "kms", "unalive" and even "suicidal" all reach the model as "unknown". That is a main reason it misses this language.

When the crisis model is retrained, the words below will be **forced into the vocabulary** however rarely they appear in the training data.

Adding a word to the vocabulary only lets the model see it. Whether the model learns to treat it as crisis depends on the labelled training examples, which come from the CAPS-approved Reddit C-SSRS data plus the slang rows. The quiz's keyword list (see `docs/q1-model-handoff.md`) is separate, and it keeps flagging these words whatever the model does.

## Proposed additions (missing from today's vocabulary)

| Group | Words | Why |
|---|---|---|
| Self-harm and suicide slang | `kms`, `kys`, `unalive`, `unalived`, `unaliving`, `sewerslide`, `ctb` | CAPS ruled these count as crisis, joking or not |
| Plain crisis words | `suicidal`, `selfharm`, `relapsed`, `hopeless` | Common in real crisis language, yet missing today |
| Tone markers | `fr`, `istg` | They change meaning ("i want to die fr" vs "lol"), so the model needs to see them |

## Already in the vocabulary (no change needed)

- **Death idioms:** `dead`, `killing`, `kill`, `die`, `dying`, `died`, `end`, `disappear`, `exist`, `existing`, `goodbye`, `gone`.
- **Distress words:** `worthless`, `burden`, `numb`, `empty`, `alone`, `trapped`, `pointless`, `tired`, `done`.
- **Tone markers:** `lol`, `lmao`, `lmfao`, `ngl`, `deadass`, `lowkey`, `highkey`, `rn`, `idk`, `tbh`, `bruh`.
- **Also present:** `suicide`, `sh`, `overdose`, `od`, `relapse`.

## Questions for CAPS

1. **Approve, edit or extend the list above.** Any word CAPS adds is forced in the same way.
2. **Emoji.** The model's tokenizer drops emoji entirely, so "i'm dead 💀" reaches the model as "i'm dead". One option is to map a few emoji to words before the model reads them, e.g. 💀 → `skull`, 😭 → `sobbing`, 🔫 → `gun`. That changes the tokenizer, so it is a bigger change; it needs a yes or no.
3. **Phrases** such as "catch the bus" and "kill myself" need no special entry. The model reads short word sequences, so the individual words are enough once they are in the vocabulary.
4. **Spelling tricks** ("k!ll myself", "s*icide") split into fragments, and the model cannot recover them. The quiz's keyword list should cover these instead.

## What happens after approval

1. Rebuild the crisis vocabulary from the training text plus this list.
2. Split the Reddit C-SSRS users into a training part and a held-out test part, so the gate is never scored on users the model learned from.
3. Retrain, then score the held-out part with the repo's gate: a recall lower bound of at least 95% and a false-alarm rate of at most 5%.
4. CAPS signs off the retrained model only if it passes.

## The gate will be hard to pass

There are 280 usable at-risk users in the dataset. If half are held out for testing (about 140), the gate allows **no misses at all**: every held-out at-risk user must be caught, and at most 5% of supportive users flagged. Today's model catches 49% and flags 32%. Expect several rounds of work, and decide with CAPS what to do if this model cannot reach the bar.
