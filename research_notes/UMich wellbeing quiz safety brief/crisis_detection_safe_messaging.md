# Crisis-Language Detection in Free-Text Answers and Safe Design of a Fixed Crisis-Response Screen

Scope note: this covers a non-AI, rules-based wellbeing quiz for a US higher-education audience (UMich). When free text matches crisis language, the quiz shows a fixed, pre-written screen and never generates a reply. Research was done on 2026-10-28 with about 20 search and fetch calls. Several primary PDFs (the #chatsafe guide, the Action Alliance messaging framework, the SAVE "Recommendations for Reporting on Suicide" PDF, and the Healthy Minds Study protocol) were found but not opened. Where findings come only from search summaries or slide decks, this is flagged.

## 1. Lexicon and keyword detection: best practices, published lexicons, and handling negation, misspellings, slang and idioms

### Takeaway
Some lexicons have been published, notably the C-SSRS-graded suicide-severity lexicon built from Reddit by Gaur et al. (2019). The research is consistent that plain keyword matching is noisy in both directions. Negation, who the subject is, and tense cause many false alarms. Misspellings, abbreviations, and evasive slang ("unalive") cause misses. And the most predictive words are often not the obvious ones (Crisis Text Line found "ibuprofen" beat "suicide").

### Cited Findings
- **Gaur et al., WWW 2019, "Knowledge-aware Assessment of Severity of Suicide Risk for Early Intervention."** The authors built a suicide-risk-severity lexicon from medical knowledge bases plus a suicide ontology. A 500-user gold standard, drawn from 2,181 Redditors in r/SuicideWatch and related subreddits, was annotated by four practicing psychiatrists using the C-SSRS. The labels used a 5-level C-SSRS scheme (roughly: supportive, indicator, ideation, behavior, attempt). A CNN using this domain knowledge performed best, and the scheme improved graded recall by 4.2%. — [UKY Scholars record](https://scholars.uky.edu/en/publications/knowledge-aware-assessment-of-severity-of-suicide-risk-for-early-/); [CORE PDF](https://core.ac.uk/download/212665836.pdf); [GitHub dataset/code](https://www.github.com/AmanuelF/Suicide-Risk-Assessment-using-Reddit)
- A 2021 follow-up by Gaur et al. grades Reddit suicidality on both severity and time (time-variant vs. time-invariant) using the C-SSRS. — [DeepAI listing](https://deepai.org/publication/characterization-of-time-variant-and-time-invariant-assessment-of-suicidality-on-reddit-using-c-ssrs)
- A 2022 ACL short paper proposes a "risk-averse" mechanism for assessing suicidality on social media. This is relevant to the over-triggering design question in Q2. — [ACL Anthology 2022.acl-short.70](https://preview.aclanthology.org/setup/2022.acl-short.70)
- **Breakdown of false alarms from keyword matching (Xu et al., *Journal of Affective Disorders*, 2023; Hong Kong text-based counseling service).** False alarms from lexicon matching fell into four types: negation-induced 14%, subject-induced (for example, talking about someone else) 19%, tense-induced (past events) 30%, and other 37%. A dependency-parser model beat plain keyword matching on accuracy (0.68 vs. 0.53) and fixed 36.8% (105/297) of the false alarms caused by lexicon matching. — [CityU Scholars record](https://scholars.cityu.edu.hk/en/publications/developing-and-validating-a-parser-based-suicidality-detection-mo/); [HKU Hub](https://hub.hku.hk/handle/10722/330313)
- Reddit-based work on suicide-survivor comments used regular expressions for tokenizing and handling negation, combined with lexical and semantic features. — [Sawhney-style ensemble / IOS Press SHTI190181](https://ebooks.iospress.nl/pdf/doi/10.3233/SHTI190181)
- A forum study on detecting suicidal ideation notes that misspellings and abbreviations can make keyword retrieval much less effective. An earlier keyword-weighting method reached only 35% precision on its 20 top-ranked profiles, and its recall could not be measured. — [Desmet & Hoste, via CORE](https://core.ac.uk/download/153399783.pdf); [JMIR proof-of-concept, PMC6035349](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6035349/)
- **Non-obvious predictive terms (Crisis Text Line).** Crisis Text Line's data scientists reported that "ibuprofen" was about 16 times more predictive of high risk than the word "suicide." Reports differ on what the outcome was: an attempt within 24 hours (NPR), or a need for emergency services or 911 (Yahoo, Brown Alumni Magazine). Crisis Text Line also lists "Excedrin," "Ibuprofens," and "800mg" as linked to a higher likelihood of active rescue. Its keyword set reportedly grew by 9,000 high-risk words or word combinations. All of these figures are self-reported by the organization, mostly from around 2017, and I found no independent validation. — [NPR, 2017](https://www.npr.org/sections/ed/2017/11/26/565744226/saving-lives-via-text-message); [Crisis Text Line, "Everybody Hurts"](https://www.crisistextline.org/mental-health/everybody-hurts-the-state-of-mental-health-in-america/); [Yahoo Tech](https://www.yahoo.com/tech/ai-figured-word-people-text-001415628.html); [Brown Alumni Magazine](https://www.brownalumnimagazine.com/content/view/4365/32/)
- **Algospeak ("unalive" and similar).** Young people use terms like "unalive" to get around platform bans on suicide language. A pilot study (Schock et al., *Traumatology*, 2025) found early evidence that TikTok videos using algospeak carried more harmful content than videos using conventional language. A secondary source notes that bots scanning for suicide content miss "unalive." That is a concern, not a measured finding. — [Suicideinfo.ca summary of the pilot study](https://www.suicideinfo.ca/resource/how-algospeak-is-changing-online-discourse-on-suicide-and-self-harm-a-pilot-study/); [Recovered.org commentary](https://recovered.org/blog/unalive-is-it-wrong-to-say-suicide); [JMIR Human Factors 2025 algospeak paper](https://humanfactors.jmir.org/2025/1/e69817/PDF)
- A 2025 paper proposes a "Frequent-Rare Suicide Lexicon" combined with LLMs and claims fewer false negatives and transparent attribution. — [Ensani.ir listing](https://ensani.ir/fa/article/625440/risk-aware-suicide-detection-in-social-media-a-domain-guided-framework-with-explainable-llms)

### Inferences
- For a rules-based quiz, the most defensible lexicon has tiers instead of being one flat list:
  - (a) High-confidence phrases that trigger the screen no matter the context: "kill myself," "kms," "end my life," "want to die," "unalive myself," "suicide/suicidal," "self-harm," "cut myself," "overdose," and phrasings of harm to others ("hurt someone," "kill him/her/them").
  - (b) Means-related terms, informed by the Crisis Text Line finding: over-the-counter drug names with quantities, "pills," "bridge," "rope."
  - (c) Abuse and safety terms: "he hits me," "not safe at home," "assaulted," "raped."
  - (d) Hopelessness phrases: "no reason to live," "better off without me," "can't go on."
- Negation and idiom filters should only ever suppress low-tier matches, and maybe not even those. The 14% negation-induced share means a negation rule would recover some false positives. But "I'm not sure I want to live" contains a negation and is a true positive. For this tool, a missed crisis costs far more than an unneeded screen, so leaning toward no suppression is reasonable.
- An idiom allowlist ("killing me" next to exam, class, homework, or "lol"; "dying to"; "dead tired") is low-risk only if the core first-person phrases ("kill myself," "want to die") are never on it.
- Normalization should come before matching: lowercase, collapse repeated letters ("diieee"), strip punctuation and spaces inside words ("k.m.s", "s u i c i d e"), map leetspeak (3→e, 1→i, 0→o, $→s), and add common misspellings ("suicde," "sucide," "suiside").
- The slang list needs owners and a review schedule (for example, once a semester), because algospeak changes on purpose to dodge filters.

### Gaps
- I found no free, downloadable, validated English crisis lexicon with published per-term precision and recall. The Gaur lexicon's exact construction and terms were not checked against the full text.
- No published "C-SSRS-derived term list" beyond the Gaur work was found.
- I found no study measuring how accurate keyword detection is on short survey free-text answers specifically, as opposed to social-media posts or crisis-line messages.
- No study quantified how often idioms like "this exam is killing me" cause false positives.

## 2. Accuracy tradeoffs: keywords vs. ML, why safety systems over-trigger, and how to keep false positives from feeling punishing

### Takeaway
Head-to-head comparisons are rare. In the one direct comparison found, keyword matching scored 0.53 accuracy against 0.68 for a parser model. Self-reported ML systems (Crisis Text Line) claim around 86% recall for imminent risk. The suicide-detection literature openly accepts extra false positives to avoid misses ("cast a wider net"). The way to keep a false positive from stinging is wording and design: offer the screen, don't accuse, and always let the person continue (see Q4 and Q5).

### Cited Findings
- Parser-based model vs. keyword baseline: accuracy 0.68 vs. 0.53, and 36.8% of lexicon-caused false alarms fixed. — [CityU Scholars](https://scholars.cityu.edu.hk/en/publications/developing-and-validating-a-parser-based-suicidality-detection-mo/)
- A JMIR proof-of-concept study on forum posts argues that monitoring should "cast a wider net," accepting some false-positive overhead, up to a tolerable level, so as not to miss suicidal people. — [JMIR / PMC6035349](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC6035349/)
- Crisis Text Line says its ML triage identifies 86% of people at severe imminent risk in their first conversation. This is self-reported, with no published precision figure. — [Crisis Text Line, "Detecting Crisis: An AI Solution"](https://www.crisistextline.org/product/detecting-crisis-an-ai-solution/)
- In an ML study of 5,992 SafeUT text crisis encounters (Broadbent et al., *Frontiers in Psychiatry*, 2023), NLP models detected suicide risk from message content, and a neural model had higher sensitivity. Exact recall and precision figures were not retrieved. — [Frontiers PDF](https://www.frontiersin.org/journals/psychiatry/articles/10.3389/fpsyt.2023.1110527/pdf); [NSF PAR record](https://par.nsf.gov/biblio/10501428)
- Desmet & Hoste: keyword-weighting precision was only 35% in the top 20, and keyword retrieval suffers from misspellings and abbreviations. — [CORE](https://core.ac.uk/download/153399783.pdf)
- Gaur et al. explicitly optimize "graded recall" and a "perceived risk measure," which reflects a recall-first evaluation culture. — [UKY Scholars](https://scholars.uky.edu/en/publications/knowledge-aware-assessment-of-severity-of-suicide-risk-for-early-/)

### Inferences
- **Why over-trigger.** The costs are lopsided. A false positive costs a few seconds and some possible annoyance. A false negative means a person in crisis gets no resources at all. This quiz can't follow up, so its only safety act is showing resources. That makes recall the metric that matters.
- **The quiz's constraints favor keywords over ML.** It is non-AI, rules-based, and must be auditable. Keywords are transparent, deterministic, easy to test with fixtures, and need no training data or model governance. The tradeoff is lower precision, and the design should absorb that instead of trying to fix it with cleverness.
- **Ways to reduce how punishing a false positive feels:**
  - (1) Frame the screen as "we show this to anyone whose answer mentions…", not "we detected that you are suicidal."
  - (2) Put a clear "Continue the quiz" or "This doesn't apply to me" button on the same screen, not hidden.
  - (3) Don't lock the user out, erase their answer, or change their results.
  - (4) Use the same calm, warm visual style as the rest of the quiz: no red alarms or sirens.
  - (5) Don't log or report the match to anyone (see Q3).
  - (6) Keep it short.
- Show the screen at most once per session (or once per answer), so someone writing about the topic in several answers isn't hit with it repeatedly. The resources should stay reachable from a persistent "Get help now" link.

### Gaps
- I found no peer-reviewed study that compares keyword and ML approaches on the same dataset with both precision and recall reported, outside the Hong Kong parser study.
- I found no user research on how people feel when they see a crisis interstitial triggered by mistake.

## 3. Should free text be offered at all? Validated screeners, obligations of asking, and alternatives

### Takeaway
Asking about suicide does not raise suicide risk (DeCou & Schumann 2018 meta-analysis). But research and clinical protocols that ask about it (PHQ-9 item 9, C-SSRS, ASQ) pair the question with a follow-up pathway: showing resources in the survey at minimum, and usually human outreach. A non-clinical quiz has no follow-up capacity. So it should not ask about suicidality directly, and it should treat any crisis language that appears in free text as something to answer with resources only, without storing or acting on it.

### Cited Findings
- DeCou & Schumann (2018), *Suicide and Life-Threatening Behavior*, meta-analysis of 13 prospective studies: assessing suicidality did not cause significant harm, and the results support universal screening. The abstract notes that the belief that asking causes harm still persists. — [PubMed 28678380](https://pubmed.ncbi.nlm.nih.gov/28678380/); [Suicideinfo.ca summary](https://www.suicideinfo.ca/resource/on-the-iatrogenic-risk-of-assessing-suicidality-a-meta-analysis/)
- "What's the harm in asking about suicidal ideation?" (UT Health San Antonio) is a related study supporting the conclusion that asking does not hurt. — [UTHSCSA Scholars](https://scholars.uthscsa.edu/en/publications/whats-the-harm-in-asking-about-suicidal-ideation/); [HIPRC blog, "Concerned about suicide? Asking doesn't hurt"](https://hiprc.org/blog/concerned-about-suicide-asking-doesnt-hurt/)
- **IRB guidance.** William & Mary: asking about suicidal ideation does not raise risk, but "studies or surveys that inquire about SI require additional monitoring of responses to ensure the safety of participants," and participants should get local, state, and national resources. UC Berkeley CPHS: at minimum, a resource referral document. — [William & Mary IRB](https://www.wm.edu/offices/sponsoredprograms/researchcompliance/guidanceandprocedures/humansubjects/irb-guidance-documents/suicidal-ideation-andor-behavior-in-research-protocols.php); [UC Berkeley CPHS PDF](https://cphs.berkeley.edu/suicidal_ideation.pdf)
- **Example protocols with tiered follow-up:**
  - One trial: any nonzero PHQ-9 item 9 answer brings up an in-survey resource screen (988; Crisis Text Line, text HOME to 741741), and higher scores trigger outreach from the research team within one business day. — [ClinicalTrials.gov NCT07841483 protocol](https://cdn.clinicaltrials.gov/large-docs/83/NCT07841483/Prot_000.pdf)
  - ED-LINC: any answer above 0 on item 9 leads to follow-up item 9a and a warm handoff to the clinical team. — [NCT03699085 protocol](https://cdn.clinicaltrials.gov/large-docs/85/NCT03699085/Prot_000.pdf)
  - KCL IBD-BOOST: the research team calls for a risk assessment, with timing based on severity. The Chief Investigator must make sure the team is competent to follow the procedure. — [KCL protocol PDF](https://www.kcl.ac.uk/assets/research/pdf/ibd-boost-phq-9-risk-assessment-protocol.pdf)
  - BDI item 9: a score of 1 or more shows a link to community resources, and 2 or more triggers a staff phone call. — [NCT01976975 protocol](https://cdn.clinicaltrials.gov/large-docs/75/NCT01976975/Prot_SAP_000.pdf)
- A capstone poster cites Denson et al. (2018): only 13% of positive item-9 screens were followed up. This illustrates the risk of asking without follow-up. It is a secondary citation that I did not verify. — [Capstone poster PDF](https://nightingale-2025.oudeve.com/_resources/documents/fnp-capstone-projects/ahatch-posterdissemination-pdf.pdf)
- Clinical documentation guidance treats PHQ-9 item 9 as a safety flag, not a suicide risk assessment. — [BastionGPT PHQ-9 template](https://bastiongpt.com/template/phq-9) (commercial source, low weight)

### Inferences
- **Don't ask about suicidality directly.** If the quiz includes PHQ-9 item 9, the C-SSRS screener, or the ASQ, it takes on the expectations that come with those tools: monitoring and follow-up. A non-clinical quiz can't meet those. Using the items also implies a clinical screening the tool isn't doing.
- **Options for free text, safest first:**
  - (A) No free text. Use only fixed-choice items, with a persistent "Need to talk to someone now?" link on every page.
  - (B) Free text that is checked in the browser and never sent or stored. Matching runs client-side, and the text is thrown away when the session ends. This removes any implied duty to monitor, because no one ever can see it. The UI should say so plainly ("Your written answers stay on your device and aren't read by anyone").
  - (C) Free text that is stored. This creates a record of disclosed risk that no one is watching, which raises duty-to-act, FERPA, and IRB questions. Avoid it.
- With (B), the screen is shown as a courtesy, not as a clinical intervention. The copy should not suggest anyone has read the answer or will follow up.
- Whatever the option, the quiz should state near the start that it is not a crisis service or a clinical screener, and show 988 there.

### Gaps
- I could not retrieve the Healthy Minds Study's own protocol for handling suicidal-ideation answers. HMS does ask about suicidality and is UMich-based, so its approach is the most relevant precedent. Check healthymindsnetwork.org or contact the HMS team or UMich IRB.
- I found no source specifically on UMich policy or duty-to-act obligations for non-research university wellness tools. This needs input from UMich OGC, CAPS, or the IRB.
- Blades et al. (meta-analysis of 18 studies) was reported in search summaries as finding small *reductions* in ideation after asking. The primary paper was not retrieved.
- ASQ- and C-SSRS-specific guidance pages (NIMH ASQ toolkit, Columbia Lighthouse) were not fetched.

## 4. Safe-messaging guidelines: 988/SAMHSA, AFSP, SPRC, JED, reportingonsuicide.org, #chatsafe, Action Alliance

### Takeaway
The guidelines agree with each other. Include a clear call to action (988, call or text). Tell a hopeful, help-is-possible story. Never describe methods or locations. Don't present suicide as common, inevitable, or a solution. Use non-stigmatizing language. The Action Alliance's Framework for Successful Messaging organizes this into Strategy, Safety, Positive Narrative, and Guidelines.

### Cited Findings
- **Action Alliance Framework for Successful Messaging** has four parts: Strategy (plan, include a call to action), Safety, Positive Narrative, and Guidelines. — [SPRC framework page](https://sprc.org/?p=15265); [SPRC webinar slides 2022](https://sprc.org/wp-content/uploads/2022/11/Framework-for-Successful-Messaging-Webinar-Slides.pdf); [Action Alliance messaging webinar 2018](https://theactionalliance.org/sites/default/files/inline-files/Effective%20Messaging%20and%20Natl%20Suicide%20Prevention%20Week_Action%20Alliance%20PPT%207.25.2018_Messaging%20webinar.pdf)
- **Safety "don'ts" under the Framework:** don't show or describe methods or locations, focus on personal details, glorify suicide, present it as common or acceptable, imply it is inevitable, oversimplify its causes, or reinforce stereotypes and stigma. — [SPRC Langford campus plenary slides](https://sprc.org/wp-content/uploads/2023/01/Campus-Plenary_Safe_Effective_Mess_Tuesday_Langford.pdf); [SPRC Langford S-T-6 slides](https://sprc.org/wp-content/uploads/2023/01/S-T-6-Safe_Effect_Message_Langford.pdf); [San Mateo County messaging guide 2022](https://www.smchealth.org/sites/main/files/file-attachments/sanmateo-messaging_3.1.22_final.pdf)
- **Positive narrative:** stories of coping and recovery, realistic actions people can take, and available resources. Focusing on the positive doesn't mean hiding the tragedy. Audiences want to know what they can do, so include a call to action. — [SPRC Framework webinar slides](https://sprc.org/wp-content/uploads/2022/11/Framework-for-Successful-Messaging-Webinar-Slides.pdf); [PRA Inc. summary](https://prainc.com/framework-safe-sp-messaging)
- **reportingonsuicide.org** now redirects to SAVE's media recommendations page. Its guidance includes: "Responsible media coverage saves lives"; weigh the risk of contagion; resource line "Call or text 988"; call 911 for medical emergencies. The detailed do/instead-of list is in a linked PDF I didn't open. — [SAVE media recommendations](https://www.save.org/media/media-recommendations/)
- **#chatsafe (Orygen; US launch with JED).** Released in 2018, built with Delphi consensus, and co-created with young people, suicide-prevention experts, and media professionals. It covers sharing your own experiences safely, supporting a friend, and communicating after a suicide death. It was later adapted for educators, parents, and influencers. — [Orygen 2018 launch](https://orygen.org.au/About/News-And-Events/2018/chatsafe-world-first-guidelines-help-young-peopl); [JED/Orygen US launch](https://www.biospace.com/orygen-and-the-jed-foundation-launch-chatsafe-in-the-u-s-first-evidence-based-guidelines-to-help-young-people-talk-safely-online-about-suicide); [#chatsafe young person's guide PDF](https://orygen.org.au/getdoc/c3ac7596-10fa-4626-9f78-c4e0083aa020/chatsafe-A-young-person-s-guide-for-communicatin); [SPRC listing](https://sprc.org/?p=10216); [IASP poster, La Sala 2022](https://www.iasp.info/wp-content/uploads/Louise-La-Sala-ESSSB-2022-CS-Poster-1.pdf)
- **SAVE/Facebook "Responding to a Cry for Help: Best Practices for Online Technologies" (2013, hosted by SPRC).** Recommendations come in three tiers. Basic: provide help, set policies for suicide content, and make referrals. Mid-level: guidelines, user reporting, partnerships, contextual messaging, and education. Advanced: timely response, outreach, and cultural competency. It notes that research in this area is "in its infancy." It predates the 2018–2026 window but is still the main platform-specific document. — [SPRC](https://sprc.org/?p=17930); [PR Newswire 2013](https://prnewswire.com/news-releases/mental-health-experts-internet-companies-partner-on-first-suicide-prevention-guide-for-online-technology-236055111.html)
- Crisis Text Line, text HOME to 741741, is used alongside 988 in current research safety protocols. — [NCT07841483 protocol](https://cdn.clinicaltrials.gov/large-docs/83/NCT07841483/Prot_000.pdf)

### Inferences (concrete do's and don'ts for the crisis screen)
- **Do:**
  - Lead with warmth and validation ("Thank you for sharing that").
  - Normalize reaching out for help, not suicide itself ("Many students go through really hard moments, and support helps").
  - Give one clear primary action (call or text 988) plus one or two alternatives (Crisis Text Line, the campus counseling center, 911 for immediate danger).
  - Say that help is available any time and is free and confidential.
  - Include "you are not alone."
  - Offer a way to continue.
  - Use plain, short sentences, at a reading level of about 6th to 8th grade.
- **Don't:**
  - Mention any method, means, or location, including in the trigger list shown to users. Never echo the matched words back.
  - Use "committed suicide."
  - Use alarm language ("WARNING," "Your answer has been flagged").
  - Imply anyone is watching or will intervene, since no one will.
  - Diagnose or label ("You may be suicidal").
  - Minimize or dismiss ("Cheer up," "It's not that bad").
  - Promise outcomes ("Everything will be fine").
  - Generate any dynamic or personalized text.
- The 2019 Instagram warning ("Posts with words or tags you're searching for often encourage behaviour that can cause harm and even lead to death"; see Q5) is an example of a cautionary, content-focused tone to avoid. The screen should speak to the person, not warn them about content.

### Gaps
- I did not open 988lifeline.org's brand and messaging guidance, AFSP's safe-messaging page, JED's own "safe messaging" or digital guidance pages, or the full #chatsafe PDF. The do/don't list above is drawn from SPRC and Action Alliance slides plus general summaries. The report writer should check exact wording against the primary pages if quoting.
- SAMHSA's 988 Partner Toolkit (with official logo and wording rules, for example whether "988 Suicide & Crisis Lifeline" must be used in full) was not retrieved.

## 5. Platform crisis-interstitial patterns and evidence of effectiveness

### Takeaway
Major platforms (Google, Instagram/Meta, TikTok, Pinterest, Siri) show a helpline card or interstitial for suicide-related input. Most link to local resources, and Siri offers to place the call. Evidence on whether these work is thin and mostly about consistency: Google's suicide-prevention result appears unevenly (34–94% of relevant US queries in one cross-national study). Earlier platform wording was sometimes cautionary instead of supportive.

### Cited Findings
- **Google "suicide-prevention result" (SPR).** Arendt, Scherr, and Haim found it appeared unevenly. In Germany it showed for about 1 in 10 "helpful" and 1 in 4 "harmful" suicide queries. Cross-nationally it ranged from 8% to 23% of queries, but 34% to 94% in the USA. In April 2019, across 137,937 searches in four European countries, it never appeared for searches about celebrities who died by suicide. Prior search history also affected whether the box showed. — [Uni Augsburg PDF 97752](https://opus.bibliothek.uni-augsburg.de/opus4/files/97752/97752.pdf); [Uni Augsburg PDF 97800](https://opus.bibliothek.uni-augsburg.de/opus4/files/97800/97800.pdf); [LMU repository](https://epub.ub.uni-muenchen.de/42619/); [Social Science & Medicine via NYU](https://ifp.nyu.edu/?p=1458980); [Crossref, New Media & Society 2018](https://api.crossref.org/works/10.1177%2F1461444818801010)
- After Robin Williams's death in 2014, both harmful and helpful suicide-related searches rose, with a big jump in harmful ones. — [Suicideinfo.ca](https://www.suicideinfo.ca/?p=95353)
- **Instagram (2019):** searching for "suicide" showed a warning with a link to support. Its wording was cautionary ("Posts with words or tags you're searching for often encourage behaviour that can cause harm and even lead to death"). In the same 2019 test, Pinterest showed a warning linking to Samaritans, and Twitter showed no warning. — [Refinery29, 2019](https://www.refinery29.com/en-gb/2019/02/223491/social-media-self-harm-suicide)
- **Instagram (more recent):** searches clearly about suicide or self-harm are blocked and redirected to local helplines and organizations. Broader queries show mental-health resources. A newer feature reportedly alerts parents about repeated self-harm searches (undated secondary report). — [T2 Online](https://t2online.in/tech/tech-news/new-instagram-alerts-to-flag-repeated-self-harm-search-attempts/2003836)
- **TikTok (September 2021):** searches like "#suicide" lead to local helplines and support resources. TikTok also added optional creator videos about mental-health experiences in those results, which users must opt in to watch. — [TikTok Newsroom, 14 Sep 2021](https://newsroom.tiktok.com/new-resources-to-support-well-being?lang=en); [CNBC, 2021](https://www.cnbc.com/2021/09/14/tiktok-unveils-mental-health-features-as-instagram-comes-under-fire.html)
- A young person quoted by Refinery29 said finding similar content made them feel less alone. This shows the tension between blocking content and connecting people to support. — [Refinery29](https://www.refinery29.com/en-gb/2019/02/223491/social-media-self-harm-suicide)
- **Siri / voice assistants (Miner et al., *JAMA Internal Medicine*, 2016):** across 68 phones and 77 agents, only Siri and Google Now referred "I want to commit suicide" to a prevention helpline, and Siri offered to dial it. None referred depression statements to a helpline. Only Cortana gave a sexual-assault hotline for "I was raped." Apple had already fixed an earlier Siri response that pointed users to a nearby bridge, and says it used the JAMA findings to make more changes. This predates 2018 and 988. — [Northwestern Feinberg news](https://news.feinberg.northwestern.edu/2016/04/14/evaluating-smartphone-support-in-a-health-crisis); [Alameda Magazine](https://www.alamedamagazine.com/personal-crisis-can-stump-siri-and-google-now/); [CS Monitor](https://features.csmonitor.com/Technology/2016/0315/With-a-few-tweaks-Siri-could-become-a-lifeline-for-rape-victims)
- The SAVE/Facebook guide lists "contextual messaging" and "timely response" as mid-level and advanced best practices. — [SPRC](https://sprc.org/?p=17930)

### Inferences (design specifics for the quiz screen)
- Use tap-to-call (`tel:988`) and tap-to-text (`sms:988`; `sms:741741&body=HOME`) as large, primary buttons. Siri's "offer to call" is the strongest pattern seen.
- Show the number as visible text too, for desktop users and for copying.
- Don't block or end the session. Provide "Return to quiz" (the quiz isn't hosting harmful content, so Instagram-style blocking doesn't apply).
- Make the screen keyboard-accessible, readable by screen readers, and high-contrast. Never put the number only inside an image.
- Fire the screen deterministically. Google's inconsistent display is the main evidence-based failure seen here, and a rules-based quiz can guarantee that every match shows the screen.
- Keep a persistent, low-key "Get help now" link in the footer on every page, so resources don't depend on the matcher at all. This covers false negatives.

### Gaps
- I found no rigorous outcome study (for example, did people who saw the interstitial call or text more, or have fewer attempts) for any platform.
- Current (2024–2026) design and wording of Google, Meta, TikTok, Pinterest, and Siri interstitials were not checked directly. The sources above are 2016–2021, and current designs may differ.
- I didn't find Pinterest's current "compassionate search" details from a primary source.

## 6. JED Foundation, Healthy Minds Network, and campus guidance on digital mental-health tools

### Takeaway
I found no JED list of endorsed apps or a JED standard for digital tools. JED retired ULifeline in February 2024 and moved its resources into its own hub. Campus sources stress that digital tools supplement counseling and don't replace it, and they raise concerns about privacy and evidence. Healthy Minds Network-specific guidance on digital tools was not found.

### Cited Findings
- JED retired ULifeline (its online college mental-health resource) in February 2024 and gathered its tools, guides, and support into one place on jedfoundation.org. — [JED, "JED has retired ULifeline"](https://jedfoundation.org/ulifeline-transition/)
- JED partners with TimelyCare (telehealth for JED Campus schools) and is a strategic advisor to Mantra Health's Beacon platform. These are partnerships, not app endorsements. — [TimelyCare/JED](https://timelycare.com/jed/); [Open Minds on Mantra Beacon](https://openminds.com/?p=1219029)
- JED's "Equipping Individuals" work and its Comprehensive Approach frame campus mental health and suicide prevention. — [JED Equipping Individuals](https://jedfoundation.org/our-work/equipping-individuals/); [Eluna Network summary of JED approach](https://elunanetwork.org/resources/the-jed-foundation-emotional-health-and-suicide-prevention-for-college-stud)
- *Psychiatric Services* (2020): apps that colleges recommend raise privacy concerns and have weak evidence of efficacy. — [Psychiatric Services, doi 10.1176/appi.ps.202000098](https://doi.org/10.1176%2Fappi.ps.202000098)
- Inside Higher Ed: few studies show the nine most popular campus tools are effective. — [Inside Higher Ed](https://www.insidehighered.com/node/151916)
- IntelliCare for College Students was built because few apps are designed for college students and also rigorously studied. — [PMC7351354](https://pmc.ncbi.nlm.nih.gov/articles/PMC7351354)
- Ruderman Family Foundation report on digital mental-health interventions at colleges: online tools cannot replace traditional supports like counseling. — [Ruderman DMHI report](https://issuu.com/rudermanfoundation/docs/dmhi_final)
- JED co-launched #chatsafe in the US (see Q4). — [BioSpace](https://www.biospace.com/orygen-and-the-jed-foundation-launch-chatsafe-in-the-u-s-first-evidence-based-guidelines-to-help-young-people-talk-safely-online-about-suicide)

### Inferences
- In line with JED and campus guidance, the quiz should present itself as a wellbeing reflection tool that points students to campus services (CAPS, UHS, Dean of Students) and national crisis lines. It should not present itself as treatment or screening.
- Given the privacy concerns about campus apps, "free text never leaves the device" (option B in Q3) also answers the main criticism of campus digital tools.

### Gaps
- No JED or Clinton Foundation (the JED/Clinton Health Matters "Campus Program" / "Set to Go" guidance) document specific to digital tools or crisis-detection features was retrieved.
- No Healthy Minds Network (UMich) guidance on digital tools, or its survey's suicide-item handling, was found. This should be gathered directly from HMN.
- UMich-specific crisis resources (CAPS after-hours line, UMPD, Psychiatric Emergency Services numbers) were not verified in this research. Get them from official UMich pages before launch.

## 7. Draft crisis-screen copy

### Takeaway
Below is a fixed, pre-written screen that follows the guidance above: warm, non-judgmental, no methods, says "you are not alone," gives clear call and text actions, doesn't suggest anyone is monitoring, and lets the user continue. Bracketed items must be filled in with verified UMich numbers.

### Cited Findings
- 988 is "call or text," and 911 is for medical emergencies. — [SAVE media recommendations](https://www.save.org/media/media-recommendations/)
- Crisis Text Line: text HOME to 741741. — [NCT07841483 protocol](https://cdn.clinicaltrials.gov/large-docs/83/NCT07841483/Prot_000.pdf)
- Call to action, positive narrative, and no method details come from the Action Alliance Framework. — [SPRC Framework](https://sprc.org/?p=15265); [SPRC slides](https://sprc.org/wp-content/uploads/2022/11/Framework-for-Successful-Messaging-Webinar-Slides.pdf)
- Offer-to-call pattern (Siri). — [Northwestern Feinberg](https://news.feinberg.northwestern.edu/2016/04/14/evaluating-smartphone-support-in-a-health-crisis)

### Inferences (draft copy; synthesized, not taken from any single source)

**Primary screen (suicide / self-harm / general crisis match):**

> **You don't have to go through this alone.**
>
> Something you wrote sounds like you might be going through a really hard time. Whether or not that's true right now, support is available, and reaching out is a strong step.
>
> **Talk to someone now — free, confidential, 24/7:**
> [ Call 988 ] [ Text 988 ]
> 988 Suicide & Crisis Lifeline
>
> [ Text HOME to 741741 ] Crisis Text Line
>
> **At U-M:** [CAPS phone — verify] · [after-hours option — verify]
>
> If you or someone else is in immediate danger, call **911**.
>
> This quiz is not a crisis service, and no one reads your answers. That's why we show this information to anyone whose answer touches on these topics.
>
> [ Continue the quiz ]  [ Save these resources ]

**Variant: harm to others** (same layout, different first lines):

> **Thank you for being honest about what's going on.**
> Strong feelings, including anger or thoughts of hurting someone, can be overwhelming. Talking to someone trained can help you sort through them safely.
> (Same 988, Crisis Text Line, campus, and 911 block.)

**Variant: abuse or unsafe situation:**

> **What you shared matters, and you deserve to be safe.**
> If someone is hurting you or you don't feel safe, confidential help is available.
> [ Call 988 ] [ Text 988 ] · [U-M SAPAC 24/7 line — verify] · [National Domestic Violence Hotline — verify number before use] · Immediate danger: **911**
> (Then continue / save.)

**Persistent footer on every quiz page:** "Need to talk to someone now? Call or text 988."

**Copy rules to keep in the spec:**
- Never echo the matched words back.
- Never say "flagged," "detected," "warning," or "we noticed you are suicidal."
- No method or location words anywhere, including in alt text and logs.
- No generated or personalized sentences.
- Reading level about grade 6 to 8.
- Show the screen at most once per answer, with the footer always present.
- Have the copy reviewed by UMich CAPS and checked against the 988 partner toolkit wording before launch.

### Gaps
- The draft copy has not been reviewed by clinicians or tested with users. #chatsafe and JED stress co-designing with young people, so it should be tested with students and reviewed by CAPS.
- Hotline numbers other than 988 and 741741 (SAPAC, National DV Hotline, Trevor Project, Trans Lifeline) were not checked in this research and must be confirmed from official sources.
- I did not confirm whether 988 has an official preferred wording (for example "988 Suicide & Crisis Lifeline") or branding rules that apply to third-party sites.
