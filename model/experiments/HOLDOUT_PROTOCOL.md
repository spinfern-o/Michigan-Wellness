# Independent holdout: collection and labeling protocol

The holdout is the only evidence for how the emotion model performs on real student answers. The quiz never logs Q1 text, so nothing can be measured after launch. Work through this checklist in order. The data never enters this repo, the loop agent's workspace, or any LLM prompt.

## 1. Before collecting anything

- [ ] Get a U-M IRB determination for collecting short free-text answers from students, before any collection. Record the determination ID and date in `experiments/final/holdout-irb.md` (no participant data in that file).
- [ ] Write consent text that states the purpose (testing an on-device classifier for a wellness resource quiz), that answers are optional, that no answer affects anyone's services, grades or records, and where the data is stored and for how long.
- [ ] Agree a crisis-disclosure path with UHC CAPS clinical leadership, the reviewers named in `reports/UMich wellbeing quiz safety brief.md`, before collection starts. At minimum:
  - every collection form shows the quiz's crisis resources: call or text 988, the campus counseling line, Michigan Medicine Psychiatric Emergency Services (24/7, 734-936-5900) and 911;
  - any response that suggests risk is handled through the agreed path and excluded from the holdout;
  - if collection is anonymous, the form says plainly that nobody will follow up, as the quiz does.
- [ ] Choose storage the IRB determination allows. It must be outside this repo and outside the machine and workspace the loop agent runs in.

## 2. Collecting

- [ ] Ask the real Q1 question, worded as the quiz shows it.
- [ ] Reach the composition quota before freezing:
  - at least `holdout.min_support_per_label` positives (protocol default 30) for every emotion: anger, disgust, fear, joy, sadness, surprise, neutral;
  - a share of short answers (≤ 5 words), indirect answers (feeling implied, not named), mixed-emotion answers and ordinary neutral answers.
- [ ] Sizing: the production gate needs the 95% CI lower bound ≥ 0.65 around a score near 0.70. With 140 rows the CI is about ±0.07, so plan on several hundred responses.
- [ ] Deidentify before anyone labels: remove names, uniqnames, emails, phone numbers, and any detail specific enough to identify a person (exact dorm room, small club names, unique events).
- [ ] Give every row a `participant_id` (a random code, not a uniqname) and a `scenario_id` (the prompt or situation it answers). The final bootstrap resamples participants, so one person's answers stay together.

## 3. Labeling

- [ ] Two annotators label every response independently using `data/ANNOTATION_GUIDE.md`. Neither sees model predictions or the other's labels. Write `annotations.csv` (`response_id, annotator, labels`), with labels `;`-joined from the 7 emotions.
- [ ] Measure agreement and record only the numbers:
  `.venv/bin/python -m qexp.holdout agreement DIR --out experiments/holdout_agreement.json`
  Its `macro_f1_a_vs_b` is the human ceiling. The production gate's macro-F1 requirement drops to (this value − 0.05) when it is below 0.75.
- [ ] A third person adjudicates disagreements into `gold.csv` (`response_id, labels`; never a text column).

## 4. Freezing (before any final evaluation)

- [ ] `.venv/bin/python -m qexp.holdout validate DIR` prints `ok`.
- [ ] `.venv/bin/python -m qexp.holdout freeze DIR` writes `experiments/holdout.lock.json` with hashes, counts and per-emotion support, and no text. Commit that file. Any change to `examples.csv` or `gold.csv` after this makes evaluation refuse.
- [ ] Only then may a human run `python -m qexp.final evaluate … --holdout DIR`, once. The loop agent never passes `--holdout`.

## Directory layout (outside the repo)

```
examples.csv     response_id, participant_id, scenario_id, text
annotations.csv  response_id, annotator, labels
gold.csv         response_id, labels
```
