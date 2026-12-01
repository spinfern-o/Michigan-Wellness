# Fixed rules keep the wellbeing quiz safe

The quiz is safe to pitch because nothing a student sees is generated, and the two small models it uses run in the browser, only break ties between equally scored resources, and can only add a crisis check, never remove one. Every recommendation comes from a published table that maps answers to scores, scores to bands, and bands to existing U-M resources across the eight dimensions of the U-M Model of Well-being. When someone types crisis language, a keyword matcher or the on-device crisis score, both running in their browser, shows the same pre-written crisis screen every time: 988, the right campus counseling line, Psychiatric Emergency Services, and 911. Nothing is generated, nothing is sent anywhere, and nothing is stored. This design avoids both ways digital mental-health tools have failed in public. In the first, a generative model said something nobody wrote or reviewed: NEDA's Tessa, Character.AI, the ChatGPT suicide lawsuits. In the second, sensitive answers leaked to third parties: Crisis Text Line/Loris, BetterHelp, Cerebral, GoodRx. Storing nothing identifiable also keeps the quiz outside FERPA education records, very likely outside HIPAA, and outside Michigan's breach law, and it allows a Low data classification. Those are positions to confirm with the Office of the General Counsel (OGC) and Information Assurance, not conclusions. Keyword matching will fire falsely on phrases like "this exam is killing me" and will miss some coded language. The design accepts extra false alarms, makes them painless, and covers misses with a "Get help now" link on every page. The cost to state openly: because the quiz is anonymous, no one can reach out to a person in crisis. The quiz can only put help in front of them.

---

## Deliverable 1: One-page safety brief

**U-M Wellbeing Quiz: Safety & Risk Brief** (Larry, AI Safety and Risk Lead)

**What it is.** A short, anonymous quiz built on the **eight dimensions** of the U-M Model of Well-being (Physical, Mental, Environmental, Financial, Occupational, Social, Intellectual, Spiritual). It points students, faculty, staff, and affiliates to **existing** U-M resources. It is not a diagnosis, a clinical screening, or a crisis service. The quiz fits the 2026–27 *Look to Michigan* theme year on Human Health and Well-Being.

**1. Fixed rules decide; two small on-device models add scores.**
- Answers → points → band per dimension → fixed resource list. The rules are in one published table with a named owner.
- The same inputs give the same results every time. Every combination of the fixed answer options is tested before launch, along with a reviewed set of Q1 test phrases.
- AI is used only by staff, offline, on public text: drafting resource blurbs, plain-language rewrites, and suggesting keyword variants. A human approves every output. Staff-side AI never touches a student's answers; the only model that reads them is the on-device classifier described below.
- Two small 1D CNNs (an emotion network and a crisis network) run in the browser on the optional Q1 answer. The emotion estimate only breaks ties between resources with equal rule scores; it never lifts a resource above one with a higher score. The crisis score can open the fixed crisis screen but never hide it. Neither model produces text, nothing leaves the device, and nothing is stored. If a model fails to load or run, the quiz falls back to the fixed rules and keywords.
- The crisis model ships only after CAPS has reviewed its training examples. Neither model has been tested on U-M data yet, so nothing here claims they work on U-M students' writing.

**2. Crisis language gets a fixed, pre-written screen.**
- An optional free-text box is checked **in the browser**. A keyword match, or an on-device crisis score at or above its threshold, shows the same crisis screen: 988 · campus counseling line · PES 24/7 · 911.
- No generated replies. Matched words are never echoed back. No one is alerted. The user can always continue.
- A **"Need to talk to someone now? Call or text 988"** footer on every page covers what the matcher misses.

**3. We store nothing sensitive.**
- No login, no answers, no scores, and no free text leave the device.
- Only anonymous counts ("quiz completed," "resource X clicked"). No Google Analytics, pixels, or session replay on quiz pages.

**4. Agency, not prescription.**
- Results say "here are some options," never "you should" or "you have."
- The disclaimer, shown at the start and on the results page, says the quiz is not a diagnosis or a crisis service, that answers stay on your device, and how to reach 988.

**5. Safe messaging.**
- The copy follows Action Alliance and SPRC guidance: a clear call to action, a message that help works, no mention of methods, no alarm language, and a reading level around grades 6–8.

**6. Review before launch.**
- **OGC** (FERPA, HIPAA hybrid entity, Michigan law, duty to act)
- **ITS Information Assurance** (data classification and hosting)
- **Privacy office**
- **ECRT** (WCAG 2.1 AA, DOJ Title II compliance date **April 26, 2027**)
- **HRPP/IRB** (a "Not Regulated" determination if the team might publish)
- **UHC CAPS clinical leadership** (crisis wording and numbers)
- **MHealthy/HR** (employee path)

**Why this design.** The failures that made headlines all began when a fixed script became generative (Tessa) or when intake answers reached third parties (BetterHelp). Our quiz does neither.

---

## Deliverable 2: Prepared Q&A for university stakeholders

**Q1. How is this not ChatGPT making decisions?**
No generative model runs at quiz time. Two small on-device classifiers only output scores from Q1: the emotion score breaks ties between equally scored resources, and the crisis score can add the crisis screen. Every other decision is a lookup table: each answer option carries points, each dimension's total falls into a band, and each band lists specific U-M resources. You can print the table, and a named team member owns it. The same inputs always produce the same results, so we can test every combination of the fixed answer options, plus a reviewed set of Q1 test phrases, before launch. A hosted LLM cannot offer that. When RAND researchers asked ChatGPT, Claude, and Gemini the same suicide-related questions 100 times each, the answers to intermediate-risk questions varied: sometimes the bots answered, sometimes they refused ([PsyPost](https://www.psypost.org/ai-chatbots-give-inconsistent-responses-to-suicide-related-questions-study-finds/)). A vendor can also change a hosted model's behavior without notice. The Raine complaint alleges that OpenAI's policy changes in May 2024 and February 2025 weakened its self-harm guardrails ([eWeek](https://www.eweek.com/news/openai-chatgpt-guardrails-lawsuit/)).

**Q2. What happens when someone types something alarming?**
The words never leave their device. Code in the browser normalizes the text (lowercase, repeated letters collapsed, spacing and leetspeak undone) and checks it against a reviewed list of crisis phrases. On any match, the quiz pauses and shows one pre-written screen. The screen offers tap-to-call and tap-to-text for 988, the person's campus counseling line, Michigan Medicine Psychiatric Emergency Services (24/7, 734-936-5900), and 911 for immediate danger. It does not repeat what they wrote, does not say they were "flagged," and does not pretend anyone is reading. A "Continue the quiz" button sits on the same screen, and their answers and results stay unchanged. What does **not** happen also matters: no one is notified, nothing is logged, and no one will follow up. We say so plainly on the screen, because implying someone is watching when no one is would be the worse failure.

**Q3. Why not use AI to catch crisis language more accurately?**
Machine learning does score better on accuracy. In one direct comparison, a parser-based model reached 0.68 accuracy versus 0.53 for keyword matching ([CityU Scholars](https://scholars.cityu.edu.hk/en/publications/developing-and-validating-a-parser-based-suicidality-detection-mo/)). But the quiz's only safety action is showing resources, so a false alarm costs a few seconds and a miss costs everything. That makes recall the metric that matters. So keywords always run first and are the guaranteed floor: a broad keyword list can be tuned for recall while staying transparent and testable, and a keyword match always opens the crisis screen. A small classifier on the student's device is a second trigger that can only add a crisis screen when its score reaches a threshold chosen to favor recall; it can never remove or suppress one. We reject an ML-only approach because a model alone can miss phrasing it never saw and its behavior cannot be fully audited line by line, which is why the keyword floor stays. The classifier ships only after CAPS has reviewed its training examples, and it has not been tested on U-M data yet. Sending free text to an AI service would also put sensitive, possibly health-related data into a system that U-M rules restrict: without a U-M contract permitting it, only LOW data may go into third-party AI tools ([Safe Computing](https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/AI-and-UM-Data)).

**Q4. Won't "this exam is killing me" trigger the crisis screen?**
Sometimes, and we accept that. The research literature on suicide detection deliberately "casts a wider net," taking on extra false positives to avoid misses ([JMIR / PMC6035349](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6035349/)). We make false alarms painless instead of trying to eliminate them. The screen says we show this to anyone whose answer touches on these topics. It keeps the quiz's calm visual style, never locks anyone out, and appears at most once per answer. A small idiom allowlist ("killing me" next to exam, class, or homework; "dead tired") may suppress low-tier matches. It never suppresses core first-person phrases such as "kill myself" or "want to die."

**Q5. What if someone in crisis uses words you didn't anticipate?**
Some will. Teens use coded terms like "unalive" specifically to get past filters ([Suicideinfo.ca](https://www.suicideinfo.ca/resource/how-algospeak-is-changing-online-discourse-on-suicide-and-self-harm-a-pilot-study/)). Crisis Text Line found that "ibuprofen" predicted high risk far better than "suicide" ([NPR](https://www.npr.org/sections/ed/2017/11/26/565744226/saving-lives-via-text-message)). We respond three ways. The list includes slang, misspellings, and phrases about means. A named owner reviews the list every semester. And crisis resources never depend on the matcher: the 988 footer is on every page, and the disclaimer at the start shows crisis options before anyone types a word.

**Q6. Shouldn't someone be alerted so CAPS can reach out?**
That would require storing identifiable disclosures and staffing a monitored inbox around the clock. An unmonitored record of crisis disclosures is the worst case, legally and ethically. Research protocols that ask about suicidality pair the question with staff follow-up, sometimes within one business day ([NCT07841483 protocol](https://cdn.clinicaltrials.gov/large-docs/83/NCT07841483/Prot_000.pdf)), and the quiz cannot meet that standard. Michigan's statutory duty to warn applies only to a treating mental health professional and to threats against a reasonably identifiable third person ([MCL 330.1946](https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-330-1946)). We treat that as a question for OGC, not a conclusion. If U-M ever wants a "contact me" feature, it should be a separate, explicit opt-in route to a staffed clinical service, with its own review.

**Q7. Do you ask directly about suicide, the way PHQ-9 item 9 does?**
No. Asking does not raise risk; a meta-analysis of 13 prospective studies found no significant harm from asking ([PubMed 28678380](https://pubmed.ncbi.nlm.nih.gov/28678380/)). But IRB guidance says surveys that ask about suicidal ideation "require additional monitoring of responses" ([William & Mary IRB](https://www.wm.edu/offices/sponsoredprograms/researchcompliance/guidanceandprocedures/humansubjects/irb-guidance-documents/suicidal-ideation-andor-behavior-in-research-protocols.php)), and a self-help quiz has no one to do that monitoring. Using clinical screening items would also suggest a screening that the quiz does not perform.

**Q8. What data do you collect and keep?**
Only anonymous counts: quiz started, quiz completed, and which resource links were clicked. We keep no answers, scores, free text, IP addresses, or user or device IDs, and we suppress small cells in any reporting. Quiz pages carry no third-party trackers. This follows U-M's own privacy practice: "minimize data collection, publish a privacy notice, give and respect choice" ([U-M privacy presentation](https://docs.google.com/presentation/d/1H2vkqx2-XavI-gB062W5Dbhl8uelOPMT/htmlpresent)). The FTC case against BetterHelp is the warning. The company shared intake-questionnaire answers with advertisers and paid $7.8M ([CyberScoop](https://cyberscoop.com/ftc-betterhelp-settlement-consumer-health-data/)). A wellbeing quiz is an intake questionnaire.

**Q9. Is this covered by FERPA or HIPAA?**
We believe neither applies to the current design, and we are asking OGC to confirm. FERPA covers records "directly related to a student" and "maintained" by the institution ([34 CFR 99.3](https://www.ecfr.gov/current/title-34/subtitle-A/part-99/subpart-A/section-99.3)). Answers scored in the browser and never stored are not maintained. HIPAA is unlikely because a wellbeing office is not a provider that bills electronically, and HIPAA's definition of PHI excludes FERPA education and treatment records ([45 CFR 160.103](https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-C/part-160/subpart-A/section-160.103)). Both answers change if we add a login, saved results, or any data flow into UHC or Michigan Medicine systems. Our open question for counsel: does U-M's HIPAA hybrid-entity designation place any part of MHealthy inside the covered component?

**Q10. Can my supervisor or HR see an employee's answers?**
No. No answers are stored, so there is nothing to see. The ADA limits employer disability-related inquiries to voluntary programs whose results stay confidential ([42 U.S.C. 12112](https://www.law.cornell.edu/uscode/text/42/12112)). GINA bars asking about family medical history ([29 CFR 1635.8](https://www.ecfr.gov/current/title-29/subtitle-B/chapter-XIV/part-1635/section-1635.8)), so the quiz never asks about it. If MHealthy ever ties the quiz to wellness incentives or points, that is a new review.

**Q11. Does this need IRB approval?**
Not if the data is used only to run and improve the quiz. IRB-HSBS treats program evaluation and quality improvement as not research ([IRB-HSBS SOPs](https://research-compliance.umich.edu/files/irbhsbssopsjuly2020revisedclean18-10-20pdfversionpdf)). If there is any chance of a poster or paper, we will request a "Not Regulated" determination **before** launch. IRBMED's guidance warns that projects with mixed research and QI intents may not qualify ([IRBMED QA/QI](https://az.research.umich.edu/medschool/guidance/quality-assurance-and-quality-improvement-qaqi-projects/)).

**Q12. Is it accessible?**
It is built to WCAG 2.1 AA from day one: keyboard-only navigation, screen-reader labels, no time limits, and phone numbers as text rather than images. SPG 601.20 covers U-M websites and mobile apps ([SPG 601.20](https://spg.umich.edu/policy/601.20)). The DOJ Title II compliance date for entities U-M's size moved to **April 26, 2027** ([Federal Register](https://www.federalregister.gov/documents/2026/04/20/2026-07663/extension-of-compliance-dates-for-nondiscrimination-on-the-basis-of-disability-accessibility-of-web)), and DOJ notes the underlying obligation applies now.

**Q13. What changes when it moves into the Michigan app?**
Three things. The app's existing analytics and crash SDKs may collect device IDs, so they need an inventory and vendor review. App-store privacy labels have to be accurate. And Title II covers mobile apps too. A Michigan app sign-in must never be attached to quiz answers. If the app adds "see past results," those results stay on the device, the user opts in, and it gets a separate review.

**Q14. Where, exactly, is AI used?**
At quiz time, two small classifiers (emotion and crisis) run in the student's browser and score Q1; they never write text, nothing leaves the device, and nothing is stored. Otherwise, only on the staff side, offline, with public text, and always with a human approving before anything ships. Examples: drafting resource descriptions in U-M GPT, plain-language and translation passes on fixed copy, and brainstorming misspellings and slang for the keyword list, which a human then reviews and freezes. These sit on the "administrative and supplementary" side that Illinois and Nevada law explicitly permit ([National Law Review](https://natlawreview.com/article/illinois-bans-ai-therapy-preserves-human-oversight-care); [Wilson Sonsini](https://www.wsgrdataadvisor.com/2025/06/nevada-passes-law-limiting-ai-use-for-mental-and-behavioral-healthcare/)). The on-device classifiers read Q1, and no other AI ever sees student answers. Nothing generates text a student sees live. The emotion score only breaks ties between equally scored resources, the crisis score can only add a crisis screen, and the crisis contacts shown are always the fixed ones.

**Q15. Who keeps the crisis numbers current, and who approved the wording?**
A named owner checks every number against official pages each semester and after any reorganization. One has already happened: CAPS and UHS merged into University Health & Counseling, and caps.umich.edu now redirects to uhc.umich.edu ([UHC](https://uhc.umich.edu/)). The crisis wording goes to UHC CAPS clinical leadership for approval before any real user sees it. We found no official U-M guidance on how student projects should present crisis resources, so we mirror UHC's own crisis page.

---

## Deliverable 3: Safety rules for Arjun (quiz design) and Haiyue (prototype build)

These rules are non-negotiable for the prototype. Any change to a rule goes through Larry.

### Where AI is and isn't used

| Allowed (offline, staff-side, human-approved) | Never allowed |
|---|---|
| Drafting resource blurbs in U-M GPT from public web text | Generating any text a quiz-taker sees at runtime |
| Plain-language, reading-level, and translation passes on fixed copy | Sending answers or free text to any model API |
| Suggesting misspellings and slang variants for the crisis list; a human reviews and freezes it | Letting a model write text or hide the crisis screen |
| Generating synthetic test phrases for matcher tests (no real user text) | Letting a model's emotion score do more than break ties between equally scored resources |
| AI-assisted code, reviewed by a human and meeting DS-18 | Adding any vendor feature that can "generate" (the Tessa failure mode) |

Background: U-M allows only LOW data in third-party AI tools without a contract ([Safe Computing](https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/AI-and-UM-Data)). Tessa's failure came when the vendor added generative answers "beyond what Tessa's creators had intended" ([NPR via KUNC](https://www.kunc.org/npr-news/2023-06-08/an-eating-disorders-chatbot-offered-dieting-advice-raising-fears-about-ai-in-health)).

### Rules for Arjun (content and scoring)

1. **Use U-M's names exactly.** Call it the "U-M Model of Well-being" with eight **dimensions**, never "petals." Use the 2025 common definitions word for word ([Model of Well-being](https://wellbeing.umich.edu/tools-resources/model-of-well-being/)). Email ModelOfWell-beingQs@umich.edu before using the model graphic or names.
2. **Publish the scoring table.** Each item option has a point value, each dimension has fixed band cut-offs, and each band maps to a fixed list of resources. Keep it in one spreadsheet with an owner and a review date. Nothing is computed outside this table.
3. **No clinical items.** No PHQ-9 item 9, C-SSRS, ASQ, or direct suicidality question. Nothing about family medical history, genetic conditions, or pregnancy (GINA).
4. **Language that offers options.** Write "Here are some options people find helpful," never "You should," "You have," or "Your score shows." Use no diagnostic labels, no risk scores, and no red/amber/green ratings on mental health.
5. **Default to fixed choices.** Recommendation: v1 has **no free-text box**. If the pitch needs one, make it optional, label it "Stays on your device; no one reads it," and follow the matcher rules below.
6. **Route by audience, not by answers.** One fixed question near the start asks "Which best describes you? Ann Arbor student / Flint student / Dearborn student / Faculty or staff / Michigan Medicine staff or learner / Other." It selects which campus lines appear. Students and employees see separate results paths, and no employer receives any report.
7. **Disclaimer on the start and results screens:** "This quiz is for reflection and finding U-M resources. It is not a diagnosis, a clinical screening, or a crisis service. Your answers stay on your device and aren't sent to or seen by anyone. If you need to talk to someone now, call or text 988."
8. **Safe-messaging copy rules:** never describe methods or locations, never use "committed suicide," never present suicide as common or as a solution, and use plain language at a grade 6–8 reading level ([SPRC Framework](https://sprc.org/?p=15265)).

### Rules for Haiyue (prototype)

1. **Everything runs in the browser.** Scoring, matching, and rendering results happen client-side. No answer, score, or free text goes into a network request, URL, query string, localStorage, or log.
2. **Crisis matcher, in order:**
   - Normalize the text: lowercase, collapse repeated letters, strip punctuation and spaces inside words, map leetspeak (3→e, 1→i, 0→o, $→s).
   - Match against a tiered list: (a) first-person crisis phrases and slang, always trigger; (b) phrases about means; (c) abuse or unsafe-at-home phrases, which show the safety variant; (d) hopelessness phrases.
   - Negation and idiom filters may only suppress tier (d), never tiers (a)–(c). Example: "I'm not sure I want to live" contains a negation and still has to trigger.
   - Store the list as one frozen file with an owner and a semester review date.
3. **Screen behavior.** The crisis screen is static HTML from the copy in Deliverable 4. Show it at most once per answer. Never echo the matched words. Keep the answer and the results unchanged. "Continue the quiz" is a visible primary-level button. No red alerts, sirens, or "WARNING" text.
4. **Tap-to-call and tap-to-text.** Use `tel:988`, `sms:988`, and `sms:741741&body=HOME` as large buttons, with every number also shown as visible text.
5. **Persistent footer on every page:** "Need to talk to someone now? Call or text 988." It covers matcher misses.
6. **No third-party scripts on quiz pages.** No Google Analytics, Meta Pixel, session replay, chat widgets, or embedded forms. Session-replay and tag tools can capture typed text. Anonymous counts use a first-party, cookieless counter only.
7. **Clear on exit.** Free-text values are wiped when the user leaves or finishes. There is no "save results" feature in v1.
8. **Tests ship with the matcher.** A fixture file of true positives must all trigger ("kms," "unalive myself," "s u i c i d e," "I'm not sure I want to live," "better off without me"). A second set of idioms is documented, triggering or not. One test checks that the screen copy matches Deliverable 4 byte for byte. Use synthetic phrases only.
9. **Accessibility.** WCAG 2.1 AA, keyboard path, focus moves to the crisis screen heading when it opens, screen-reader labels on all buttons, no time limits.
10. **Model and keywords together.** The crisis screen opens when `keywordHit || modelCrisisScore >= threshold`. The model can add a crisis screen and can never remove one. Never log or display the scores or emotions. If the models fail to load or run, fall back to the fixed rules and keywords only.
11. **Test data only.** The prototype is never demoed with real people's real answers until the sign-offs in Deliverable 5 are done.

### What is never stored, anywhere

Answers. Scores and bands. Free text. Whether the crisis screen fired. Which crisis contact someone tapped. IP address linked to quiz activity. Login identity. Device IDs. Anything in a URL. The only things kept are anonymous totals for "started," "completed," and "resource link clicked" (by resource, excluding crisis lines).

---

## Deliverable 4: Crisis-screen wording (paste-ready)

**Verification rule used here.** A number counts as verified if it was read on a fully loaded official page during research on 2026-10-28, or confirmed by two independent sources. Anything seen only in a search-engine excerpt, or only on a page that is not the provider's own, is marked **[VERIFY]**. Recheck every number on the live page the week before launch.

### Primary screen (suicide, self-harm, or general crisis match)

```
You don't have to go through this alone.

Something you wrote sounds like you might be going through a really hard time.
Whether or not that's true right now, support is here, and reaching out is a strong step.

Talk to someone now. Free, confidential, 24/7:

[ Call 988 ]  [ Text 988 ]
988 Suicide & Crisis Lifeline · chat at 988lifeline.org

[ Text HOME to 741741 ]
Crisis Text Line

At U-M:

Ann Arbor students: UHC Counseling and Psychological Services (CAPS)
[ Call 734-764-8312 ]  Press 0 after hours to reach a mental health professional.
During open hours you can walk in: Michigan Union, 4th floor.

Flint students: UM-Flint CAPS
[ Call 810-762-3456 ]  Press 0 evenings, weekends, and holidays for CAPS After Hours.

Dearborn students: UM-Dearborn CAPS
[ Call 313-593-5430 ]  Press 2 after 5 p.m., on weekends, or during closures.

Anyone, any age, any time: Michigan Medicine Psychiatric Emergency Services
[ Call 734-936-5900 ]  University Hospital, 1500 E. Medical Center Dr. (Emergency Department entrance)

Faculty and staff: for urgent help, use 988 or Psychiatric Emergency Services above.
For counseling, contact FASCCO at 734-936-8660 [VERIFY] (all academic campuses,
including Flint and Dearborn) or, for Michigan Medicine staff and learners,
OCWR at 734-763-5409 [VERIFY]. These are not 24/7 lines.

If you or someone else is in immediate danger, call 911.
Flint campus: UM-Flint DPS 810-762-3333 · Dearborn campus: Campus Police 313-593-5333

This quiz isn't a crisis service, and no one reads your answers.
We show this to anyone whose answer touches on these topics.

[ Continue the quiz ]   [ See more U-M support options ]
```

"See more U-M support options" links to https://uhc.umich.edu/emergencyurgent-care. When the user picked a campus at the start, show that campus's block first and collapse the others under "Other campuses."

### Variant: thoughts of harming someone else

Replace the first two lines with the text below. Keep the rest of the primary screen, and move the 911 line to the top.

```
Thank you for being honest about what's going on.

Strong feelings, including anger or thoughts of hurting someone, can be overwhelming.
Talking with someone trained can help you sort through them safely.

If anyone is in immediate danger, call 911.
```

### Variant: abuse or not feeling safe

```
What you shared matters, and you deserve to be safe.

If someone is hurting you, or you don't feel safe, confidential help is available.

[ Call SAPAC 24/7: 734-936-3333 ]
U-M Sexual Assault Prevention and Awareness Center: support for sexual assault,
harassment, stalking, and relationship violence.
(Students, staff, and faculty. [VERIFY] whether SAPAC serves the Flint and Dearborn campuses.)

[ Call 988 ]  [ Text 988 ]
National Domestic Violence Hotline: 800-799-7233 [VERIFY]
Flint: YWCA SAFE Center 810-238-7233 [VERIFY]

If you are in immediate danger, call 911.

[ Continue the quiz ]   [ See more U-M support options ]
```

### Footer (every page)

```
Need to talk to someone now? Call or text 988.
```

### Number verification status

| Entry | Number | Status | Source |
|---|---|---|---|
| 988 Suicide & Crisis Lifeline | Call or text 988 | Verified (UHC crisis block; SAVE) | [UHC](https://uhc.umich.edu/); [SAVE](https://www.save.org/media/media-recommendations/) |
| Crisis Text Line | Text HOME to 741741 | Verified (official site excerpt plus research protocol) | [crisistextline.org](https://www.crisistextline.org/); [NCT07841483](https://cdn.clinicaltrials.gov/large-docs/83/NCT07841483/Prot_000.pdf) |
| UHC CAPS Ann Arbor | 734-764-8312, press 0 after hours | Verified | [UHC Emergency/Urgent Care](https://uhc.umich.edu/emergencyurgent-care) |
| Michigan Medicine PES | 734-936-5900, 24/7, all ages | Verified | [UHC](https://uhc.umich.edu/); [UHC Emergency/Urgent Care](https://uhc.umich.edu/emergencyurgent-care) |
| SAPAC crisis line | 734-936-3333, 24 hours | Verified | [SAPAC](https://sapac.umich.edu/) |
| UM-Flint CAPS | 810-762-3456, press 0 after hours | Verified | [UM-Flint CAPS Crisis Services](https://www.umflint.edu/caps/crisis-services/) |
| UM-Flint DPS | 810-762-3333 | Verified | [UM-Flint CAPS Crisis Services](https://www.umflint.edu/caps/crisis-services/) |
| UM-Dearborn CAPS | 313-593-5430, press 2 after hours | Verified | [UM-Dearborn CAPS Emergency](https://umdearborn.edu/counseling-and-psychological-services-caps/emergency-crisis) |
| UM-Dearborn Campus Police | 313-593-5333 | Verified | [UM-Dearborn CAPS Emergency](https://umdearborn.edu/counseling-and-psychological-services-caps/emergency-crisis) |
| FASCCO (faculty/staff) | 734-936-8660 | **[VERIFY]** (search excerpt only) | [Contact FASCCO](https://hr.umich.edu/benefits-wellness/health-well-being/mental-emotional-health/mental-health-counseling-consultation-services/faculty-staff-counseling-consultation-office-fascco/contact-fascco) |
| OCWR (Michigan Medicine) | 734-763-5409 | **[VERIFY]** (search excerpt only; hours unconfirmed) | [UHR OCWR](https://hr.umich.edu/benefits-wellness/health-well-being/mental-emotional-health/mental-health-counseling-consultation-services/michigan-medicine-office-counseling-workplace-resilience) |
| National DV Hotline | 800-799-7233 | **[VERIFY]** (listed by UM-Dearborn, not checked at provider) | [UM-Dearborn CAPS Emergency](https://umdearborn.edu/counseling-and-psychological-services-caps/emergency-crisis) |
| YWCA SAFE Center (Flint) | 810-238-7233 | **[VERIFY]** (listed by UM-Flint, not checked at provider) | [UM-Flint CAPS Crisis Services](https://www.umflint.edu/caps/crisis-services/) |
| Trevor Project (LGBTQ+ youth) | Text START to 678-678; call 1-866-488-7386 | **[VERIFY]** both (excerpt; phone only on UM-Flint page). Not on screen yet | [Trevor Get Help](https://www.thetrevorproject.org/get-help/); [UM-Flint](https://www.umflint.edu/caps/crisis-services/) |
| 988 TTY | 711, then 1-800-799-4889 | **[VERIFY]** (UM-Flint page only). Not on screen yet | [UM-Flint](https://www.umflint.edu/caps/crisis-services/) |
| Michigan Medicine staff keyword | Text UMICH to 741741 | **[VERIFY]** keyword and audience. Not on screen | [OCWR](https://wellnessoffice.med.umich.edu/office-of-counseling-and-workplace-resilience) |
| Veterans Crisis Line | UM-Flint lists 1-800-273-8255, press 1 | **Do not use**: that is the old Lifeline number. [VERIFY] current instructions on va.gov | [UM-Flint](https://www.umflint.edu/caps/crisis-services/) |
| PES secondary | 734-996-4747 | Official but left off to keep one number | [Michigan Medicine Bipolar Clinic](https://www.uofmhealth.org/our-care/specialties-services/bipolar-clinic) |
| Unknown PES excerpt | 800-525-5188 | **Do not use**: unidentified | — |

Results-page entries, not for the crisis screen:
- Dean of Students: 734-764-7420. Voicemail after hours; use for "worried about a friend" or "support after an incident." [VERIFY]
- UHC Nurse Advice: 734-764-8320, day or night. Verified ([UHC](https://uhc.umich.edu/emergencyurgent-care)).
- MHealthy: 734-647-7888, weekdays 8–4:30; a wellbeing program, not a crisis service. [VERIFY]

Name correction: UHC's page still calls 988 the "National Suicide Prevention Lifeline," which is its pre-2022 name. Use "988 Suicide & Crisis Lifeline" ([UHC Emergency/Urgent Care](https://uhc.umich.edu/emergencyurgent-care)).

---

## Deliverable 5: Legal and privacy sign-off checklist

*This is a list of questions for counsel and reviewing offices. It is not legal advice, and every "likely" below is a position to be confirmed. Phases: **P0** pitch with test data only; **P1** pilot on wellbeing.umich.edu; **P2** Michigan app.*

| ☐ | Who | What to ask or confirm | When |
|---|---|---|---|
| ☐ | **UHC CAPS clinical leadership** (plus UM-Flint and UM-Dearborn CAPS for their blocks) | Approve crisis-screen wording, the trigger list, and the numbers. Confirm no item implies diagnosis. Decide whether to mention that emergency department fees may apply at PES. | Before any real user (end of P0) |
| ☐ | **Office of the General Counsel** | (1) With client-side scoring and no storage, are answers outside FERPA "education records"? (2) Does U-M's HIPAA hybrid-entity designation put MHealthy or any hosting path inside the covered component? (3) Is U-M outside the FTC Health Breach Notification Rule, and does the quiz fall outside the "personal health record" definition? (4) Is a self-help quiz a "mental health service" under MCL 330.1748? (5) Is there any duty to act when no identifiable data exists, given *Nguyen v. MIT*-type reasoning and Michigan case law, which we have not researched? (6) Is parental notice needed for under-18 students? (7) What is our FOIA exposure for aggregate counts? (8) Approve the disclaimer and privacy-notice wording. | Before P1 |
| ☐ | **ITS Information Assurance + unit Security Unit Liaison** | Record the data classification (we propose Low: no answers stored), using the Data Classification Self Assessment Tool. Confirm hosting on a service the Sensitive Data Guide approves for that class. Trigger a DS-20 vendor review if any vendor is involved. Set the retention period for server logs that capture IP addresses. | Before P1; again at P2 |
| ☐ | **Privacy office** (privacy@umich.edu; [VERIFY] the named privacy officer) | Quiz-specific privacy notice. Confirm Google Analytics and all third-party trackers are removed from quiz pages, since the central umich.edu notice describes GA. Confirm retention. | Before P1 |
| ☐ | **ECRT + ITS accessibility team** | SPG 601.20 compliance; WCAG 2.1 AA audit; DOJ Title II compliance by April 26, 2027 for web and app. | Before P1; again at P2 |
| ☐ | **HRPP / IRB-HSBS** | Written "Not Regulated" determination (program evaluation/QI) if any publication or external presentation is possible. | Before collecting any counts |
| ☐ | **MHealthy + U-M HR (Benefits) + Michigan Medicine Compliance** | Employee path: no individual employee data reaches supervisors or HR. Whether reusing MHealthy content touches the HIPAA covered component. No incentive tie-ins without ADA/GINA review. | Before P1, if MHealthy content or branding is used |
| ☐ | **Well-being Collective** (ModelOfWell-beingQs@umich.edu) and the site owner of wellbeing.umich.edu ([VERIFY] owner) | Appropriate use of the Model of Well-being names, definitions, and graphic. Hosting approval. | Before P1 |
| ☐ | **Brand office** ([VERIFY] whether Michigan Marketing & Design is the current name) | Logo and brand use. | Before P1 |
| ☐ | **Procurement Services + IA** | Contract security and privacy terms. Only if a vendor-hosted quiz, form, or analytics tool is used. | Before signing any vendor |
| ☐ | **Michigan app owner (ITS)** | SDK and analytics inventory, app-store privacy labels, no sign-in attached to answers, on-device-only storage for any "past results." | Before P2 |
| ☐ | **Central compliance office** ([VERIFY] name and whether review is expected) | Cross-check against institutional compliance obligations. | Before P1 |

**Policy references to cite correctly:**
- **SPG 601.12** is now the *Institutional Data Stewardship Policy*.
- **SPG 601.33** is *Security of Personally Owned Devices That Access or Maintain Sensitive University Data* (updated Feb 16, 2026). It matters only if staff view quiz data on personal devices ([SPG 601.33](https://spg.umich.edu/policy/601.33)).
- **SPG 601.20** covers accessibility ([SPG 601.20](https://spg.umich.edu/policy/601.20)).
- **SPG 601.27** covers information security ([Safe Computing classification](https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/classification-levels)).
- SPG 601.07 (responsible use) was not reviewed and should be read before P1.

---

## Every public failure started with generation or leakage

The cautionary tales fall into two groups, and the quiz is designed against both. The first group is **generated content nobody approved**. NEDA took its Tessa chatbot offline in late May 2023, within 24 hours of an activist's screenshots showing it recommending a deficit of up to 1,000 calories a day ([NPR](https://www.npr.org/sections/health-shots/2023/06/08/1180838096/)). Tessa had started as a scripted, rules-based bot, and NEDA's CEO said the vendor changed it to generate "new answers beyond what Tessa's creators had intended" ([NPR via KUNC](https://www.kunc.org/npr-news/2023-06-08/an-eating-disorders-chatbot-offered-dieting-advice-raising-fears-about-ai-in-health)). That is the most important precedent for this pitch. The harm arrived **at the moment a fixed script became generative**, so change control that forbids adding generation matters as much as the initial design. Koko disclosed in January 2023 that GPT-3 had helped write replies to about 4,000 people without their knowledge, and its co-founder said the replies felt "weird, empty" ([NBC News](https://www.nbcnews.com/tech/internet/chatgpt-ai-experiment-mental-health-tech-app-koko-rcna65110)). Character.AI, its founders, and Google agreed in January 2026 to settle *Garcia* and related suits over a 14-year-old's suicide ([AP via WTOP](https://wtop.com/national/2026/01/google-and-chatbot-maker-character-to-settle-lawsuit-alleging-chatbot-pushed-teen-to-suicide/)). *Raine v. OpenAI* alleges ChatGPT advised a 16-year-old on methods ([ABC17/AP](https://abc17news.com/news/2025/08/27/parents-of-16-year-old-sue-openai-claiming-chatgpt-advised-on-his-suicide-2/)), and seven more suits followed in November 2025 ([AP via KAIT8](https://www.kait8.com/2025/11/07/openai-faces-7-lawsuits-claiming-chatgpt-drove-people-suicide-delusions)). OpenAI's defense that ChatGPT pointed Raine to crisis resources **"more than 100 times"** ([MediaNama](https://www.medianama.com/2025/11/223-openai-denies-blame-in-teen-suicide-cites-safety-tools/)) actually supports a fixed design: repeated referrals did not stop the same system from producing harmful content in the same conversation. Even after working with 170+ clinicians, OpenAI describes its improvements as reducing undesired responses, not eliminating them, and its clinicians agreed on the ideal response only 71–77% of the time ([eWeek](https://www.eweek.com/news/openai-chatgpt-sensitive-responses/)). A student team cannot validate open-ended generation to a higher standard than that.

The second group is **sensitive data flowing to third parties**. Crisis Text Line shared "anonymized" conversation data with its for-profit spinoff Loris.ai until an FCC commissioner intervened in January 2022 ([FCC Carr letter](https://www.fcc.gov/sites/default/files/carr-letter-ctl-01312022.pdf)). The FTC's first Health Breach Notification Rule case hit GoodRx for leaking data through pixels and SDKs, with a $1.5M penalty ([Proskauer](https://privacylaw.proskauer.com/2023/03/articles/data-privacy-laws/ftcs-one-two-punch-on-data-tracking-and-health-privacy/)). BetterHelp paid **$7.8M** over intake-questionnaire answers shared with Facebook and Snapchat ([CyberScoop](https://cyberscoop.com/ftc-betterhelp-settlement-consumer-health-data/)), and Cerebral paid **$7M** in 2024 ([Becker's](https://www.beckershospitalreview.com/healthcare-information-technology/why-the-ftc-is-cracking-down-on-healthcare-data-sharing/)). Italy fined Replika's developer €5M in May 2025 ([Insurance Journal/Reuters](https://www.insurancejournal.com/news/international/2025/05/20/824403.htm)). The lesson for Haiyue is concrete: an analytics tag on a results page that records `result=high_distress` is the BetterHelp failure on a small scale. Woebot is a quieter warning. It was mostly scripted, and it shut down its consumer app in June 2025, which its founder attributed largely to the cost of meeting FDA requirements ([STAT News](https://www.statnews.com/2025/07/02/woebot-mental-health-chatbot-shuts-down-founder-says-ai-moving-faster-than-regulators/)). Staying a resource navigator, not a treatment, keeps the quiz out of that pathway.

Regulation now draws the same line. **Illinois** (HB 1806, August 2025) bans AI therapy and "therapeutic decision-making" but excludes self-help and educational materials and allows administrative AI, with fines up to $10,000 per violation ([National Law Review](https://natlawreview.com/article/illinois-bans-ai-therapy-preserves-human-oversight-care)). **Nevada** AB 406 bars AI that delivers mental-health care but allows scheduling and billing uses ([Wilson Sonsini](https://www.wsgrdataadvisor.com/2025/06/nevada-passes-law-limiting-ai-use-for-mental-and-behavioral-healthcare/)). **Utah** HB 452 requires mental-health chatbots to disclose that they are AI and bars selling users' health data ([Future of Privacy Forum](https://fpf.org/blog/chatbots-in-check-utahs-latest-ai-legislation/)). **California** SB 243 (effective January 2026) and **New York** GBL Article 47 (effective November 2025) require companion bots to detect suicidal ideation and refer users to crisis services ([ASTHO](https://www.astho.org/communications/blog/2026/legislative-snapshot-suicide-prevention-infrastructure-and-ai-chatbots/); [NY Governor](https://www.governor.ny.gov/news/governor-hochul-pens-letter-ai-companion-companies-notifying-them-safeguard-requirements-are)). The quiz meets that intent more reliably than a bot can, because its trigger is deterministic. Federally, the FTC opened a 6(b) study of seven AI-companion companies in September 2025 ([FTC Holyoak statement](https://www.ftc.gov/system/files/ftc_gov/pdf/statement-holyoak-ai-6b-study_0.pdf)). At the FDA's November 2025 advisory committee meeting, **none** of the 1,200+ authorized AI-enabled devices was cleared for a mental-health use of generative AI ([Psychiatric Times](https://www.psychiatrictimes.com/view/fda-committee-meets-on-generative-ai-digital-mental-health-devices)). The APA's November 2025 advisory said GenAI tools' ability to "safely guide someone experiencing crisis is limited and unpredictable" ([APA press release](https://www.apa.org/news/press/releases/2025/11/ai-wellness-apps-mental-health)). U-M itself is not anti-AI. It offers U-M GPT and Maizey, but it bars sensitive data from AI services without a contract that permits it ([Safe Computing](https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/AI-and-UM-Data)). So the honest framing for stakeholders is not "AI is banned." It is that **a rules-based quiz never needs that review at all**. The positive precedents point the same way. YOU at College, built with Colorado State and deployed on about 160 campuses, is built around curated content and self-checks ([ABC/GMA](https://goodmorningamerica.com/news/story/young-americans-created-apps-address-mental-health-crisis-76183076)). Togetherall uses human moderators and states that it "does not provide crisis response services" ([Colorado Mountain College](https://coloradomtn.edu/student-services/togetherall/)). Neither publicly documents its crisis-keyword logic, so the quiz cannot copy a proven template.

## Keyword matching buys auditable recall at the cost of precision

The research is blunt about keywords. In the Hong Kong counseling-service study, keyword matching produced false alarms from negation (14%), talk about someone else (19%), past tense (30%), and other causes (37%), and its accuracy trailed a parser model **0.53 to 0.68** ([CityU Scholars](https://scholars.cityu.edu.hk/en/publications/developing-and-validating-a-parser-based-suicidality-detection-mo/)). Misspellings and abbreviations make keyword retrieval much less effective, and one early keyword-weighting method reached just **35% precision** on its 20 top-ranked profiles ([Desmet & Hoste via CORE](https://core.ac.uk/download/153399783.pdf)). The biggest predictors are often not obvious words. Crisis Text Line reported that "ibuprofen" was about 16 times more predictive of high risk than "suicide," although that is the organization's own 2017 figure and has not been independently validated ([NPR](https://www.npr.org/sections/ed/2017/11/26/565744226/saving-lives-via-text-message)). The research also found **no validated, downloadable English crisis lexicon** with per-term precision and recall, and no study of keyword accuracy on short survey answers. The tiered list in Deliverable 3 is therefore a reasoned starting point for CAPS to review, not a validated instrument, and the report says so.

Keywords still win for this tool, for three reasons. First, the quiz cannot follow up, so its single safety act is showing resources. That makes a miss far costlier than a false alarm, and the suicide-detection literature explicitly accepts extra false positives on those grounds ([JMIR / PMC6035349](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6035349/)). Second, keyword matching is deterministic and runs in the browser, so free text never has to leave the device. An ML or LLM classifier on a server would mean sending and storing sensitive text, so that is rejected. A small classifier that runs on the device is accepted only as an added trigger: the fixed keyword list stays as the floor that no model can override, and the classifier's training data is reviewed by CAPS before it ships. Third, the main documented failure of platform crisis cards is **inconsistency**. Google's suicide-prevention box appeared for anywhere from 34% to 94% of relevant US queries in one cross-national study ([Uni Augsburg](https://opus.bibliothek.uni-augsburg.de/opus4/files/97752/97752.pdf)). A rule that always fires on a match removes that failure entirely. The design absorbs imprecision instead of fighting it. False alarms are framed as "we show this to anyone whose answer touches on these topics," not as detection. Misses are covered by the always-present 988 footer. Algospeak is handled by a list owner who reviews it each semester, because terms like "unalive" exist to get around filters ([Suicideinfo.ca](https://www.suicideinfo.ca/resource/how-algospeak-is-changing-online-discourse-on-suicide-and-self-harm-a-pilot-study/)).

Safe-messaging guidance shapes what the screen says. The Action Alliance's Framework for Successful Messaging asks for strategy, safety, a positive narrative, and a clear call to action ([SPRC](https://sprc.org/?p=15265)). Its safety rules prohibit describing methods or locations, presenting suicide as common or inevitable, and reinforcing stigma ([SPRC Langford slides](https://sprc.org/wp-content/uploads/2023/01/Campus-Plenary_Safe_Effective_Mess_Tuesday_Langford.pdf)). SAVE's media guidance, now the destination of reportingonsuicide.org, pairs "Call or text 988" with 911 for medical emergencies ([SAVE](https://www.save.org/media/media-recommendations/)). The platform history shows what to avoid. Instagram's 2019 warning that posts "can cause harm and even lead to death" addressed the content rather than the person ([Refinery29](https://www.refinery29.com/en-gb/2019/02/223491/social-media-self-harm-suicide)). Siri's offer to dial the helpline was the strongest pattern in the 2016 JAMA study of voice assistants ([Northwestern Feinberg](https://news.feinberg.northwestern.edu/2016/04/14/evaluating-smartphone-support-in-a-health-crisis)), which is why the screen uses tap-to-call buttons. The draft wording has not been tested with students or reviewed by clinicians. #chatsafe's guidelines were co-created with young people ([Orygen](https://orygen.org.au/About/News-And-Events/2018/chatsafe-world-first-guidelines-help-young-peopl)), and the quiz copy should get the same treatment through a short student test plus CAPS review.

## Storing nothing is the legal strategy

Almost every legal question collapses if no identifiable answer is ever kept. FERPA applies to records "maintained" by the institution ([34 CFR 99.3](https://www.ecfr.gov/current/title-34/subtitle-A/part-99/subpart-A/section-99.3)). Its health-or-safety exception only *permits* disclosure when an "articulable and significant threat" exists in a record ([34 CFR 99.36](https://www.ecfr.gov/current/title-34/subtitle-A/part-99/subpart-D/section-99.36)), so with no record there is nothing to disclose. Michigan's breach law covers names linked to SSNs, ID numbers, or financial accounts, not medical information ([MCL 445.63](https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-445-63)). Mental Health Code confidentiality binds holders of records from mental health services ([MCL 330.1748](https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-330-1748)), which is why answers must never flow to CAPS or Michigan Medicine systems. The FTC's Health Breach Notification Rule reaches non-HIPAA "vendors of personal health records," meaning records that can draw on multiple sources ([Federal Register](https://www.federalregister.gov/documents/2024/05/30/2024-10855/health-breach-notification-rule)). A single-session quiz scored in the browser is a poor fit, though a for-profit SDK in the Michigan app could reintroduce that risk. Washington's My Health My Data Act excludes government agencies ([RCW 19.373](https://app.leg.wa.gov/RCW/default.aspx?cite=19.373&full=true)), so it serves only as a design benchmark. U-M's own classification makes the stakes concrete. "Other identifiable health/medical information" is **High**, while public, non-identifiable data can be **Low** ([Safe Computing: Examples by Level](https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/examples-by-level)). One design choice, no stored answers, moves the project from IA determinations and High-approved hosting to an ordinary web page.

The tradeoff deserves a direct statement in any meeting with OGC or CAPS. Anonymity means the university **gains no knowledge** of a specific person at risk. That limits duty-to-act and mandated-reporting exposure (Michigan's child-abuse reporting law depends on knowledge), and it also means no one can reach out. Courts elsewhere have recognized a limited university duty when the institution has actual knowledge. *Nguyen v. MIT* (Massachusetts, 2018) is the commonly cited example, and the research did not check Michigan case law, so that question goes to counsel. The research also left several items open: U-M's formal HIPAA hybrid-entity designation, MHealthy's privacy practices, the current EEOC position on wellness incentives, U-M's standard for web-log retention, and the full text of SPG 601.07 and DS-20. Each appears in the checklist instead of being assumed. Finally, the DOJ Title II date is **April 26, 2027**, not April 2026, after an interim final rule ([Federal Register](https://www.federalregister.gov/documents/2026/04/20/2026-07663/extension-of-compliance-dates-for-nondiscrimination-on-the-basis-of-disability-accessibility-of-web)). Any slide still showing the old date should be fixed.

## Conclusion

The strongest argument for this pitch reverses the usual AI-safety posture. Most teams try to prove their model is safe enough. This team can show that no generative model is in the loop, that the two on-device classifiers only break ties in a published scoring table and can only add a crisis screen, and that everything a student sees was written, reviewed, and tested by a person. The real risk is not the design but drift: a vendor feature that "helpfully" adds generation, an analytics tag added for a dashboard, a "save my results" button that quietly creates High data, or a crisis number that goes stale after the next reorganization. The CAPS-to-UHC merger already happened, and UHC's own page still uses the pre-2022 name for 988. Larry's lasting job is therefore change control more than initial review. That means named owners for the scoring table, the keyword list, and the number directory; a semester review cadence; and a standing rule that any new data flow or generative feature reopens the checklist.

The second takeaway is that the quiz's honest limit is also its pitch. It cannot rescue anyone, and saying so on the crisis screen ("no one reads your answers") is more trustworthy than the false reassurance that got chatbots sued. A tool that reliably puts 988, the right campus line, and PES in front of every person who types something alarming, every time, on every campus, and that tells people the truth about what happens next, does what a resource navigator should do during U-M's Human Health and Well-Being theme year ([University Record](https://record.umich.edu/articles/human-health-and-well-being-named-as-next-u-m-theme-year/)).

---

## Deliverable 6: Citations

**U-M resources and crisis lines**
- University Health & Counseling home (caps.umich.edu redirects here): https://uhc.umich.edu/
- UHC Emergency/Urgent Care: https://uhc.umich.edu/emergencyurgent-care
- Michigan Medicine Psychiatric Emergency Service: https://www.uofmhealth.org/our-care/specialties-services/psychiatric-emergency-service
- Psychiatric Emergency Department, University Hospital: https://www.uofmhealth.org/locations-list/psychiatric-emergency-department-university-hospital
- Michigan Medicine Bipolar Clinic (PES secondary number): https://www.uofmhealth.org/our-care/specialties-services/bipolar-clinic
- SAPAC: https://sapac.umich.edu/
- DPSS Contact Us: https://www.dpss.umich.edu/about/contact-us
- Dean of Students, Critical Incident Response: https://deanofstudents.umich.edu/student-support/critical-incident-response/
- UM-Flint CAPS Crisis Services: https://www.umflint.edu/caps/crisis-services/
- UM-Dearborn CAPS Emergency Crisis: https://umdearborn.edu/counseling-and-psychological-services-caps/emergency-crisis
- Contact FASCCO: https://hr.umich.edu/benefits-wellness/health-well-being/mental-emotional-health/mental-health-counseling-consultation-services/faculty-staff-counseling-consultation-office-fascco/contact-fascco
- FASCCO services for Dearborn, Flint, out of state: https://hr.umich.edu/benefits-wellness/health-well-being/mental-emotional-health/mental-health-counseling-consultation-services/faculty-staff-counseling-consultation-office-fascco/services-dearborn-flint-out-state-faculty-staff
- UHR OCWR page: https://hr.umich.edu/benefits-wellness/health-well-being/mental-emotional-health/mental-health-counseling-consultation-services/michigan-medicine-office-counseling-workplace-resilience
- Michigan Medicine Office of Counseling and Workplace Resilience: https://wellnessoffice.med.umich.edu/office-of-counseling-and-workplace-resilience
- Contact MHealthy: https://hr.umich.edu/benefits-wellness/health-well-being/mhealthy/about-mhealthy/contact-mhealthy
- U-M Well-being Collective: https://wellbeing.umich.edu/
- U-M Model of Well-being: https://wellbeing.umich.edu/tools-resources/model-of-well-being/
- University Record, Human Health and Well-Being theme year: https://record.umich.edu/articles/human-health-and-well-being-named-as-next-u-m-theme-year/
- 988 Lifeline: https://988lifeline.org/
- Crisis Text Line: https://www.crisistextline.org/
- The Trevor Project, Get Help: https://www.thetrevorproject.org/get-help/

**Crisis detection and safe messaging**
- Gaur et al. 2019, suicide-risk severity lexicon: https://scholars.uky.edu/en/publications/knowledge-aware-assessment-of-severity-of-suicide-risk-for-early-/
- Xu et al. 2023, parser vs. keyword detection: https://scholars.cityu.edu.hk/en/publications/developing-and-validating-a-parser-based-suicidality-detection-mo/
- Desmet & Hoste, keyword retrieval limits: https://core.ac.uk/download/153399783.pdf
- JMIR proof-of-concept, "cast a wider net": https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6035349/
- NPR 2017, Crisis Text Line predictive terms: https://www.npr.org/sections/ed/2017/11/26/565744226/saving-lives-via-text-message
- Algospeak pilot study summary: https://www.suicideinfo.ca/resource/how-algospeak-is-changing-online-discourse-on-suicide-and-self-harm-a-pilot-study/
- DeCou & Schumann 2018 meta-analysis: https://pubmed.ncbi.nlm.nih.gov/28678380/
- William & Mary IRB guidance on suicidal ideation: https://www.wm.edu/offices/sponsoredprograms/researchcompliance/guidanceandprocedures/humansubjects/irb-guidance-documents/suicidal-ideation-andor-behavior-in-research-protocols.php
- NCT07841483 protocol (tiered resource and outreach model): https://cdn.clinicaltrials.gov/large-docs/83/NCT07841483/Prot_000.pdf
- SPRC, Framework for Successful Messaging: https://sprc.org/?p=15265
- SPRC Langford campus plenary slides: https://sprc.org/wp-content/uploads/2023/01/Campus-Plenary_Safe_Effective_Mess_Tuesday_Langford.pdf
- SAVE media recommendations: https://www.save.org/media/media-recommendations/
- #chatsafe launch (Orygen): https://orygen.org.au/About/News-And-Events/2018/chatsafe-world-first-guidelines-help-young-peopl
- Arendt, Scherr & Haim, Google suicide-prevention result: https://opus.bibliothek.uni-augsburg.de/opus4/files/97752/97752.pdf
- Refinery29 2019, platform warnings: https://www.refinery29.com/en-gb/2019/02/223491/social-media-self-harm-suicide
- Miner et al. 2016, voice assistants (Northwestern): https://news.feinberg.northwestern.edu/2016/04/14/evaluating-smartphone-support-in-a-health-crisis

**Precedents and cautionary tales**
- NPR on NEDA Tessa: https://www.npr.org/sections/health-shots/2023/06/08/1180838096/
- NPR via KUNC, Tessa vendor change: https://www.kunc.org/npr-news/2023-06-08/an-eating-disorders-chatbot-offered-dieting-advice-raising-fears-about-ai-in-health
- NBC News on Koko: https://www.nbcnews.com/tech/internet/chatgpt-ai-experiment-mental-health-tech-app-koko-rcna65110
- FCC Carr letter on Crisis Text Line: https://www.fcc.gov/sites/default/files/carr-letter-ctl-01312022.pdf
- Proskauer on GoodRx: https://privacylaw.proskauer.com/2023/03/articles/data-privacy-laws/ftcs-one-two-punch-on-data-tracking-and-health-privacy/
- CyberScoop on BetterHelp: https://cyberscoop.com/ftc-betterhelp-settlement-consumer-health-data/
- Becker's on Cerebral: https://www.beckershospitalreview.com/healthcare-information-technology/why-the-ftc-is-cracking-down-on-healthcare-data-sharing/
- AP via WTOP, Character.AI settlement: https://wtop.com/national/2026/01/google-and-chatbot-maker-character-to-settle-lawsuit-alleging-chatbot-pushed-teen-to-suicide/
- ABC17/AP, Raine v. OpenAI: https://abc17news.com/news/2025/08/27/parents-of-16-year-old-sue-openai-claiming-chatgpt-advised-on-his-suicide-2/
- eWeek, Raine amended complaint: https://www.eweek.com/news/openai-chatgpt-guardrails-lawsuit/
- MediaNama, OpenAI response: https://www.medianama.com/2025/11/223-openai-denies-blame-in-teen-suicide-cites-safety-tools/
- AP via KAIT8, seven further suits: https://www.kait8.com/2025/11/07/openai-faces-7-lawsuits-claiming-chatgpt-drove-people-suicide-delusions
- eWeek, OpenAI sensitive-conversation update: https://www.eweek.com/news/openai-chatgpt-sensitive-responses/
- STAT News on Woebot shutdown: https://www.statnews.com/2025/07/02/woebot-mental-health-chatbot-shuts-down-founder-says-ai-moving-faster-than-regulators/
- Reuters via Insurance Journal, Replika fine: https://www.insurancejournal.com/news/international/2025/05/20/824403.htm
- PsyPost, RAND inconsistency study: https://www.psypost.org/ai-chatbots-give-inconsistent-responses-to-suicide-related-questions-study-finds/
- Stanford GSE, LLM stigma study: https://ed.stanford.edu/news/exploring-dangers-ai-mental-health-care
- ABC/GMA, YOU at College: https://goodmorningamerica.com/news/story/young-americans-created-apps-address-mental-health-crisis-76183076
- Colorado Mountain College, Togetherall: https://coloradomtn.edu/student-services/togetherall/

**Regulation and guidance**
- National Law Review, Illinois HB 1806: https://natlawreview.com/article/illinois-bans-ai-therapy-preserves-human-oversight-care
- Wilson Sonsini, Nevada AB 406: https://www.wsgrdataadvisor.com/2025/06/nevada-passes-law-limiting-ai-use-for-mental-and-behavioral-healthcare/
- Future of Privacy Forum, Utah HB 452: https://fpf.org/blog/chatbots-in-check-utahs-latest-ai-legislation/
- ASTHO, California SB 243: https://www.astho.org/communications/blog/2026/legislative-snapshot-suicide-prevention-infrastructure-and-ai-chatbots/
- NY Governor, AI companion safeguards: https://www.governor.ny.gov/news/governor-hochul-pens-letter-ai-companion-companies-notifying-them-safeguard-requirements-are
- FTC 6(b) Holyoak statement: https://www.ftc.gov/system/files/ftc_gov/pdf/statement-holyoak-ai-6b-study_0.pdf
- Psychiatric Times, FDA advisory committee: https://www.psychiatrictimes.com/view/fda-committee-meets-on-generative-ai-digital-mental-health-devices
- APA health advisory press release: https://www.apa.org/news/press/releases/2025/11/ai-wellness-apps-mental-health
- U-M Safe Computing, AI and U-M Data: https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/AI-and-UM-Data

**Legal and privacy**
- 34 CFR 99.3 (FERPA definitions): https://www.ecfr.gov/current/title-34/subtitle-A/part-99/subpart-A/section-99.3
- 34 CFR 99.36 (health-or-safety exception): https://www.ecfr.gov/current/title-34/subtitle-A/part-99/subpart-D/section-99.36
- ED/HHS Joint Guidance on FERPA and HIPAA: https://studentprivacy.ed.gov/resources/joint-guidance-application-ferpa-and-hipaa-student-health-records
- 45 CFR 160.103 (PHI definition): https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-C/part-160/subpart-A/section-160.103
- FTC Health Breach Notification Rule final rule: https://www.federalregister.gov/documents/2024/05/30/2024-10855/health-breach-notification-rule
- Washington My Health My Data Act, RCW 19.373: https://app.leg.wa.gov/RCW/default.aspx?cite=19.373&full=true
- 42 U.S.C. 12112 (ADA): https://www.law.cornell.edu/uscode/text/42/12112
- 29 CFR 1635.8 (GINA): https://www.ecfr.gov/current/title-29/subtitle-B/chapter-XIV/part-1635/section-1635.8
- MCL 445.63 (Identity Theft Protection Act): https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-445-63
- MCL 330.1748 (Mental Health Code confidentiality): https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-330-1748
- MCL 330.1946 (duty to warn): https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-330-1946
- Safe Computing, classification levels: https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/classification-levels
- Safe Computing, examples by level: https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/examples-by-level
- Safe Computing, third-party vendor security and compliance: https://safecomputing.umich.edu/protect-the-u/protect-your-unit/third-party-vendor-security-compliance
- SPG 601.33: https://spg.umich.edu/policy/601.33
- SPG 601.20: https://spg.umich.edu/policy/601.20
- Federal Register 2026-07663, DOJ Title II extension to April 26, 2027: https://www.federalregister.gov/documents/2026/04/20/2026-07663/extension-of-compliance-dates-for-nondiscrimination-on-the-basis-of-disability-accessibility-of-web
- U-M privacy presentation: https://docs.google.com/presentation/d/1H2vkqx2-XavI-gB062W5Dbhl8uelOPMT/htmlpresent
- IRB-HSBS SOPs: https://research-compliance.umich.edu/files/irbhsbssopsjuly2020revisedclean18-10-20pdfversionpdf
- IRBMED QA/QI guidance: https://az.research.umich.edu/medschool/guidance/quality-assurance-and-quality-improvement-qaqi-projects/
