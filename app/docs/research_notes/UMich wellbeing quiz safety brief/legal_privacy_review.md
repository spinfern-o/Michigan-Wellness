# Legal, Privacy, and Institutional Review for a U-M Wellbeing Quiz

Scope: a short, anonymous-by-default wellbeing quiz that points students, employees, and affiliates to existing U-M resources. It may be hosted on wellbeing.umich.edu and may later move into the Michigan app. Covers US federal law, Michigan law, and U-M policy as of October 2026. **This is not legal advice.** Every conclusion below is framed as a question for the Office of the General Counsel (OGC) to confirm.

Source-confidence convention. Claims marked **[verified]** were read from the cited page during this session (Oct 28, 2026). Claims marked **[reg text, not re-fetched]** cite the official regulation or statute from background knowledge; the URL is the authoritative location, but the text was not re-read this session, so the report writer should treat it as well-established but unconfirmed here.

Corrections to the brief's assumptions (important for the writer):
- **SPG 601.33 is not "Security of Personal Data."** Its current title is "Security of Personally Owned Devices That Access or Maintain Sensitive University Data" (updated Feb 16, 2026). It matters only if staff view quiz data on personal devices. [verified] — [SPG 601.33](https://spg.umich.edu/policy/601.33)
- **SPG 601.12 is now titled "Institutional Data Stewardship Policy."** "Institutional Data Resource Management" appears to be an older name; that was not verified. [verified current title] — [Safe Computing classification page](https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/classification-levels)
- **The DOJ ADA Title II web/app deadline is no longer April 2026.** An interim final rule on Apr 20, 2026 moved it to **April 26, 2027** for entities of 50,000 or more, which includes U-M. [verified] — [Federal Register 2026-07663](https://www.federalregister.gov/documents/2026/04/20/2026-07663/extension-of-compliance-dates-for-nondiscrimination-on-the-basis-of-disability-accessibility-of-web)

---

## 1. FERPA: are quiz answers "education records," when would they become so, and how does the health-or-safety exception apply?

### Takeaway
FERPA covers "education records": records directly related to a student and maintained by the institution or someone acting for it. Answers scored only in the browser and never stored, or stored only as non-identifiable aggregates, are almost certainly not education records. They would likely become education records once they are tied to a uniqname, UMID, or other identifier and kept by the university or its vendor. The health-or-safety emergency exception permits disclosure; it does not require it, and it would only matter if identifiable records existed.

### Cited Findings
- FERPA defines "education records" as records "directly related to a student" and "maintained by an educational agency or institution or by a party acting for the agency or institution." "Personally identifiable information" includes direct identifiers and indirect identifiers or information that would let a reasonable person in the school community identify the student. [reg text, not re-fetched] — [34 CFR 99.3](https://www.ecfr.gov/current/title-34/subtitle-A/part-99/subpart-A/section-99.3)
- The health-or-safety emergency exception lets an institution disclose PII from education records without consent to "appropriate parties" in connection with an emergency if knowledge of the information is necessary to protect the health or safety of the student or others. The institution must find an "articulable and significant threat," and must record the threat and the parties it disclosed to. [reg text, not re-fetched] — [34 CFR 99.36](https://www.ecfr.gov/current/title-34/subtitle-A/part-99/subpart-D/section-99.36); recordkeeping at [34 CFR 99.32(a)(5)](https://www.ecfr.gov/current/title-34/subtitle-A/part-99/subpart-D/section-99.32)
- The ED/HHS Joint Guidance on FERPA and HIPAA was last updated in December 2019. It was first issued in November 2008 and later revised with more FAQs. [verified] — [studentprivacy.ed.gov Joint Guidance page](https://studentprivacy.ed.gov/resources/joint-guidance-application-ferpa-and-hipaa-student-health-records)
- U-M classifies "Student education records (FERPA)" as **Moderate** sensitivity data. [verified] — [Safe Computing: Examples by Level](https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/examples-by-level)

### Inferences
- Answers scored client-side and never sent to a server create no record "maintained" by U-M, so FERPA is not triggered. The same is true for anonymous aggregate counts, such as "N users chose resource X," with no identifiers or small-cell detail.
- Triggers that could create education records include: requiring Weblogin (Shibboleth/Okta) or Michigan app sign-in and saving results; logging IP address plus timestamp plus answers in ways that could be re-linked; storing free-text; and letting a vendor keep identified responses. Small-cell aggregates, for example a single respondent from a small program, could count as indirect PII.
- If the Michigan app version shows "your past results," those results become identified records. Question for counsel: would they be education records for students, and HR or personnel-adjacent records for employees?
- Question for counsel: if the quiz never stores identified data, there is nothing to disclose under 99.36. Confirm that U-M has no obligation to build a capability to identify respondents in order to "act."

### Gaps
- The 2019 Joint Guidance PDF itself (hhs.gov) returned HTTP 403, so its FAQ wording on treatment records and emergencies was not re-read. The writer should cite the summary above, or counsel should pull the PDF.

---

## 2. HIPAA, the FERPA–HIPAA relationship, the FTC Health Breach Notification Rule, and state consumer health data laws

### Takeaway
A quiz run by a non-provider wellbeing office, with no billing or provider relationship, is very unlikely to be a HIPAA covered function. U-M is generally understood to be a HIPAA hybrid entity in which Michigan Medicine is the covered component. Student-health and CAPS records about students are FERPA "treatment records" or education records, which are excluded from HIPAA's definition of PHI. The FTC Health Breach Notification Rule (HBNR) is unlikely to reach a public university, and a one-time, client-scored quiz probably is not a "personal health record" in any case. Washington's My Health My Data Act (MHMDA) expressly excludes government agencies.

### Cited Findings
- **HIPAA/FERPA carve-out:** HIPAA's definition of PHI excludes individually identifiable health information in education records covered by FERPA and in FERPA "treatment records." [reg text, not re-fetched] — [45 CFR 160.103 ("protected health information")](https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-C/part-160/subpart-A/section-160.103)
- **Treatment records:** records on an eligible student (18 or older, or in postsecondary education) made or kept by a physician, psychiatrist, psychologist, or other recognized professional acting in that capacity, used only in treatment, and disclosed only to treating providers. They are excluded from "education records." [reg text, not re-fetched] — [34 CFR 99.3 ("education records" (b)(4))](https://www.ecfr.gov/current/title-34/subtitle-A/part-99/subpart-A/section-99.3)
- **Joint Guidance:** last updated December 2019. [verified] — [studentprivacy.ed.gov](https://studentprivacy.ed.gov/resources/joint-guidance-application-ferpa-and-hipaa-student-health-records). Its framework holds that a university clinic serving only students keeps FERPA (not HIPAA) records, and that HIPAA applies to records of non-student patients when the clinic conducts standard electronic transactions. [Joint Guidance content, not re-read due to 403 on the PDF]
- U-M OGC publishes a HIPAA Privacy and Security FAQ. It was found in search but not read. — [ogc.umich.edu HIPAA FAQ](https://ogc.umich.edu/?p=113)
- U-M classifies "Protected health information (HIPAA)" and "Other identifiable health/medical information" as **High**. Counseling or mental-health data is not listed by name; the closest entry is "Other identifiable health/medical information" (High). [verified] — [Safe Computing: Examples by Level](https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/examples-by-level)
- **FTC HBNR scope:** it applies to "vendors of personal health records" and related entities that are *not covered by HIPAA*. It requires notice to individuals, the FTC, and sometimes the media (when 500 or more residents of a state are affected). [verified] — [Federal Register, HBNR final rule (May 30, 2024)](https://www.federalregister.gov/documents/2024/05/30/2024-10855/health-breach-notification-rule)
- **2024 expansion:** the FTC voted 3–2 on Apr 26, 2024 to extend the rule to health apps. To be a PHR vendor, an offering must relate "more than tangentially to health." A PHR must be an electronic record that has "the technical capacity to draw information from multiple sources" and is "managed, shared, and controlled by or primarily for the individual." The rule took effect July 29, 2024. [verified] — [Covington Inside Privacy](https://www.insideprivacy.com/health-privacy/ftc-issues-final-rule-to-expand-scope-of-the-health-breach-notification-rule/); [Akerman](https://www.akerman.com/en/perspectives/ftcs-updated-health-breach-notification-rule-puts-health-app-developers-on-notice.html)
- The FTC's business guide gives as an example a health app that "can sync with a consumer's fitness tracker" as likely a PHR vendor, and says "You're not a vendor of personal health records if you're covered by HIPAA." [verified] — [FTC: Complying with the HBNR](https://www.ftc.gov/business-guidance/resources/complying-ftcs-health-breach-notification-rule-0)
- **WA MHMDA:** "Regulated entity' does not mean government agencies, tribal nations, or contracted service providers when processing consumer health data on behalf of the government agency." HIPAA covered entities and business associates are also exempt. [verified] — [RCW 19.373](https://app.leg.wa.gov/RCW/default.aspx?cite=19.373&full=true); see also [FPF policy brief](https://fpf.org/wp-content/uploads/2023/04/FPF-Legislation-Policy-Brief_-The-Washington-My-Health-My-Data-Act-Public-Version.pdf), [Goodwin](https://www.goodwinlaw.com/en/insights/publications/2024/03/alerts-technology-hltc-my-health-my-data-act-mhmda)
- MHMDA would treat self-reported mental-health or wellbeing data as "consumer health data." The WA AG's FAQ says regulated entities must "prominently publish a link to its consumer health data privacy policy on its homepage." [verified] — [WA AG MHMDA FAQ](https://www.atg.wa.gov/protecting-washingtonians-personal-health-data-and-privacy)

### Inferences
- A quiz run by a wellbeing office is not a health care provider that bills electronically, and it is not a health plan. It is therefore likely outside HIPAA unless it is built or operated *by or for* Michigan Medicine (for example, a Michigan Medicine vendor or Michigan Medicine IT hosting it). Question for counsel: does U-M's hybrid-entity designation put any part of the wellbeing office or MHealthy inside the covered component? If so, would hosting or analytics choices make Michigan Medicine a business associate or covered party?
- The quiz should not push answers into UHS, CAPS, or Michigan Medicine systems, such as an EHR intake or a pre-filled appointment form. Doing so could turn quiz answers into treatment records or PHI and pull in HIPAA or the treatment-records rules. A plain referral link that carries no answers avoids this.
- FTC HBNR: the FTC Act generally reaches for-profit "corporations," and state instrumentalities are generally outside FTC jurisdiction. Question for counsel: as a constitutionally autonomous public university, is U-M outside HBNR? Even if it were inside, a single-session quiz scored in the browser, with no syncing and no multi-source data, likely falls outside the "PHR" definition. Risk could arise from a third-party vendor or SDK (for example, a for-profit quiz platform or an analytics SDK in the Michigan app) that itself acts as a PHR-related entity.
- State consumer-health laws: MHMDA excludes government agencies, so it serves only as a design benchmark. Adopting its practices anyway is low-cost: no sale or sharing of health data, a clear privacy notice, no geofencing, and consent before collecting. Other states (Nevada, Connecticut) have similar laws, but this session did not check their government exemptions.

### Gaps
- U-M's formal HIPAA hybrid-entity designation document and the list of covered components were not retrieved.
- No source found on whether the FTC has ever asserted HBNR jurisdiction over a public university.
- The Joint Guidance PDF could not be fetched (403).

---

## 3. Employee answers: ADA, GINA, employer access, and MHealthy

### Takeaway
If the university as employer collects identifiable wellbeing or mental-health answers from employees, the ADA's limits on disability-related inquiries and medical confidentiality apply. GINA applies if questions touch family medical history. Keeping the quiz anonymous, voluntary, and without incentives, and never letting supervisors or HR see individual answers, avoids most of these issues. This session could not confirm MHealthy's specific privacy practices.

### Cited Findings
- ADA Title I limits employer medical examinations and disability-related inquiries of current employees to those that are "job-related and consistent with business necessity." It permits *voluntary* medical exams and histories in an employee health program, and requires that the results be kept confidential and stored separately. [statute, not re-fetched] — [42 U.S.C. 12112(d)(4)](https://www.law.cornell.edu/uscode/text/42/12112); [29 CFR 1630.14(d)](https://www.ecfr.gov/current/title-29/subtitle-B/chapter-XIV/part-1630/section-1630.14)
- GINA Title II bars employers from requesting genetic information, which includes family medical history. Narrow exceptions exist for voluntary wellness programs with written authorization, and information may be reported to the employer only in aggregate. [reg text, not re-fetched] — [29 CFR 1635.8](https://www.ecfr.gov/current/title-29/subtitle-B/chapter-XIV/part-1635/section-1635.8)
- U-M classifies "Employee records (multiple types)" as **Moderate**, and identifiable health information as **High**. [verified] — [Safe Computing: Examples by Level](https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/examples-by-level)
- U-M HR publishes a HIPAA notice for its health plans (found in search, not read). — [hr.umich.edu HIPAA notice](https://hr.umich.edu/sites/default/files/hipaa-notice.pdf)
- A search for MHealthy-specific privacy terms (for example, whether supervisors can see results) returned nothing specific. [verified absence in search results]

### Inferences
- Questions for counsel and HR: (a) If the quiz is anonymous, offers no incentive, and gives no individual data to the employer, is it an "inquiry" under the ADA at all? (b) If MHealthy or benefits later tie the quiz to incentives or wellness points, the ADA/GINA wellness-incentive rules come into play. (The EEOC's 2016 incentive rules were vacated in *AARP v. EEOC* (D.D.C. 2017); the replacement status was not checked this session.) (c) Never ask about family history, genetic conditions, or pregnancy.
- Separation of roles: the wellbeing office should not share individual employee responses with supervisors, HR, or the unit, and should design the system so it cannot. Aggregate reports by unit should suppress small cells, for example by not reporting any count under about 10, so a supervisor cannot single out an employee.
- If MHealthy content is reused, Michigan Medicine Compliance or MHealthy should confirm whether that content sits inside the HIPAA covered component (for example, if it comes from a group health plan wellness program).

### Gaps
- MHealthy's privacy notice and assessment data practices were not found. The writer should flag this as "to be confirmed with MHealthy."
- The current EEOC position on wellness-program incentives after 2017 was not checked.

---

## 4. Michigan law: breach notification, Mental Health Code confidentiality and duty to warn, and minors

### Takeaway
Michigan's breach law covers only name plus SSN, driver's license or state ID number, or financial account credentials. An anonymous quiz holding no such data is outside it. The Mental Health Code's confidentiality section (MCL 330.1748) binds holders of records of mental health service recipients. A self-help quiz is probably not "mental health services," but CAPS or Michigan Medicine involvement would change that. Michigan's statutory duty to warn (MCL 330.1946) is narrow: it applies to a treating mental health professional and to threats against a reasonably identifiable third person, not to self-harm. Some students are under 18, so age questions apply.

### Cited Findings
- **Identity Theft Protection Act (MCL 445.63):** "Agency" includes "a department, board, commission, office, agency, authority, or other unit of state government of this state," including state institutions of higher education. "Personal information" means a resident's first name or initial plus last name linked to an SSN, a driver's license or state ID number, or a financial account or card number with its access code. Medical information is **not** included. A separate term, "personal identifying information," does include "medical records or information." [verified] — [MCL 445.63](https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-445-63)
- **MCL 330.1748:** Information in a recipient's record and other information acquired while providing mental health services "shall be kept confidential and is not open to public inspection." It applies to the department, community mental health programs, licensed facilities, and contract providers. Disclosure without consent is allowed where there is "a compelling need for disclosure based upon a substantial probability of harm to the recipient or other individuals." Last amended by 2016 PA 559, effective Apr 10, 2017. [verified] — [MCL 330.1748](https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-330-1748)
- **MCL 330.1946 (duty to warn):** "If a patient communicates to a mental health professional who is treating the patient a threat of physical violence against a reasonably identifiable third person and the recipient has the apparent intent and ability to carry out that threat in the foreseeable future," the professional must act, by hospitalizing the patient or by trying to warn the third person and notifying police. "Except as provided in this section, a mental health professional does not have a duty to warn a third person." [verified] — [MCL 330.1946](https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-330-1946)
- **Minors:** Michigan's age of majority is 18 [statute, not re-fetched] — [MCL 722.52](https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-722-52). A minor 14 or older may request and receive outpatient mental health services without parental consent, with limits (generally 12 sessions or 4 months) [statute, not re-fetched] — [MCL 330.1707](https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-330-1707).
- FERPA rights pass to the student on reaching 18 *or* on attending a postsecondary institution. Under-18 U-M students therefore hold their own FERPA rights. [reg text, not re-fetched] — [34 CFR 99.3 ("eligible student")](https://www.ecfr.gov/current/title-34/subtitle-A/part-99/subpart-A/section-99.3)

### Inferences
- Breach law: if no names, SSNs, driver's license numbers, or account credentials are collected, Michigan breach notification is not triggered. However, U-M's own incident-response policies (SPG 601.25, referenced in SPG 601.33) still apply to any exposure of High data. [601.25 referenced at [SPG 601.33](https://spg.umich.edu/policy/601.33); not read]
- Mental Health Code: question for counsel. Is a non-clinical self-screening quiz a "mental health service," and is the wellbeing office a "holder"? Probably not. If CAPS clinicians write, operate, or receive the results, it could become one. That is another reason not to route answers to clinical staff.
- Minors: question for counsel. Does an anonymous, non-clinical self-help quiz that only gives referrals need any parental notice or consent for 17-year-old students? Most likely not, since FERPA rights rest with the student and no services are given, but confirm. COPPA covers only children under 13 and commercial operators, so it is not expected to apply. That is an inference; confirm if the quiz could reach K-12 audiences, such as summer programs. If someone discloses abuse, Michigan's mandated-reporter law (MCL 722.623) applies to certain university employees with *knowledge*. Not storing free-text keeps the system from "receiving" such disclosures. [MCL 722.623 not fetched]
- Michigan FOIA: U-M is a public body under Michigan FOIA (MCL 15.231 et seq.). Stored quiz data, even aggregate, could be requested. Identifiable data would likely be exempt as a clearly unwarranted invasion of privacy, but the safest course is not to keep it. [inference; FOIA statute not fetched]

### Gaps
- MCL 330.1707, 722.52, 722.623, and the Michigan FOIA were not re-fetched this session.

---

## 5. U-M policies (SPG), data classification, privacy statement, security and vendor review, accessibility, analytics

### Takeaway
The quiz's data classification drives most of the requirements. Answers tied to an identity would be **High**, as "other identifiable health/medical information." Fully anonymous, aggregate-only data can arguably be **Low** or **Moderate**. Any vendor-hosted part triggers the Third Party Vendor Security and Compliance review (DS-20), and High data needs an Information Assurance (IA) determination. Accessibility is governed by SPG 601.20, enforced by ECRT, and by the DOJ Title II rule, whose compliance date is now April 26, 2027 and which covers web and mobile apps.

### Cited Findings
- **Classification levels:** U-M has four levels: Restricted, High, Moderate, Low. High means "Disclosure could cause significant harm…usually subject to legal and regulatory requirements due to data that are individually identifiable, highly sensitive, and/or confidential." Low means public data that anyone may access. The page points to SPG 601.12 (Institutional Data Stewardship) and SPG 601.27 (Information Security). [verified] — [Safe Computing: Classification Levels](https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/classification-levels)
- **Examples:** High includes PHI, "Other identifiable health/medical information," and "Sensitive identifiable human subject research." Moderate includes FERPA records, employee records, human subject research, and "UMID numbers associated with names." Low includes public websites. [verified] — [Examples by Level](https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/examples-by-level)
- The Sensitive Data Guide to IT Services lists which U-M services may store which data types. [verified exists] — [safecomputing.umich.edu/dataguide](https://safecomputing.umich.edu/dataguide/). A Data Classification Self Assessment Tool launched in April 2025. [verified] — [Safe Computing newsletter](https://safecomputing.umich.edu/safe-computing-newsletter/wed-04092025-1200/new-data-classification-self-assessment-tool)
- **Third-party vendor review:** this is required "whenever a vendor-hosted product or service will store, process, or transmit university data outside the U-M IT environment." It is governed by the **Third Party Vendor Security and Compliance Standard (DS-20)**. High or Restricted data, or complex cases, "require an Information Assurance (IA) determination." The unit's Security Unit Liaison coordinates. Procurement Services handles legal documents. Reassessment is needed when the vendor, service, or data classification changes. Locally installed software that keeps data in-house falls under DS-13 instead. [verified] — [Safe Computing: Third Party Vendor Security & Compliance](https://safecomputing.umich.edu/protect-the-u/protect-your-unit/third-party-vendor-security-compliance)
- **SPG 601.33** (Security of Personally Owned Devices…): sensitive university data may be kept on personal devices only when needed for university duties. Lost or compromised devices must be reported within 24 hours under SPG 601.25. Updated Feb 16, 2026. [verified] — [SPG 601.33](https://spg.umich.edu/policy/601.33)
- **SPG 601.20** (Electronic and Information Technology Accessibility): issued and updated June 20, 2022, next review June 20, 2027. It covers websites and web, desktop, and mobile apps. Internally built tools must follow U-M's Technical Accessibility Guidelines, and purchased tools must meet the Accessibility Specs. The VPIT-CIO and the ECRT Executive Director oversee it, and ECRT enforces it and handles exceptions. The policy page does not itself name a WCAG version. [verified] — [SPG 601.20](https://spg.umich.edu/policy/601.20)
- **DOJ ADA Title II rule:** compliance for public entities of 50,000 or more moved from Apr 24, 2026 to **Apr 26, 2027** by an interim final rule (91 Fed. Reg. 20902, Apr 20, 2026). The underlying standard is WCAG 2.1 AA (the 2018 version), covering web content and mobile apps. DOJ says entities keep "an ongoing obligation" under Title II regardless of the date. [verified] — [Federal Register 2026-07663](https://www.federalregister.gov/documents/2026/04/20/2026-07663/extension-of-compliance-dates-for-nondiscrimination-on-the-basis-of-disability-accessibility-of-web); [ADA.gov fact sheet](https://www.ada.gov/resources/2024-03-08-web-rule/); [UPCEA (applies to public colleges)](https://upcea.edu/doj-extends-accessibility-deadline-to-april-2027-policy-matters-april-2026/). Jackson Lewis notes that a separate HHS Section 504 web-accessibility deadline in May 2026 applies to HHS funding recipients. [verified] — [Jackson Lewis](https://www.jacksonlewis.com/insights/doj-extends-public-entities-compliance-deadline-ada-related-website-accessibility-hhss-may-2026-deadline-still-looms)
- **Privacy statement:** U-M's privacy statement says the university will "strive to protect individual privacy" and "use information only for the purpose for which it was collected," citing Regents' Bylaw 14.07. [verified via search snippet] — [U-M Privacy Statement](https://umich.edu/about/privacy-statement/). The central website privacy notice covers umich.edu and says units may have their own notices. It describes Google Analytics cookies used to "count visits and traffic sources," and a third-party tracker shows it was revised in February 2026. [verified via search snippet] — [U-M Website Privacy Notice](https://www.umich.edu/about/privacy)
- U-M privacy guidance (a slide deck) lists web best practices: "MINIMIZE DATA COLLECTION, PUBLISH A PRIVACY NOTICE, GIVE AND RESPECT CHOICE," and directs questions to privacy@umich.edu. [verified via search snippet; the deck's provenance is not fully confirmed] — [U-M privacy presentation](https://docs.google.com/presentation/d/1H2vkqx2-XavI-gB062W5Dbhl8uelOPMT/htmlpresent)

### Inferences
- Classification question for IA: (a) answers scored client-side and never sent: no institutional data is created, and the page itself is Low. (b) anonymous aggregate event counts with no IP or user ID: likely Low or Moderate. (c) any identified or re-linkable responses: High, needing a High-approved service from the Sensitive Data Guide, an IA determination for any vendor, and stricter access controls. Use the Self Assessment Tool and keep a record.
- Google Analytics or other trackers on a mental-health quiz page could send page paths, URL parameters, or events (such as `result=high_distress`) to Google, which would be third-party disclosure of health-adjacent data. The central notice discloses GA in general but is not tailored to sensitive pages. Recommend no GA on the quiz page and results views, or at least no event or URL data that encodes answers. Confirm with the Privacy Office.
- Michigan app: moving the quiz into the app brings in the app's analytics and crash SDKs, the app-store privacy disclosures, and the Title II mobile-app requirement. It needs its own vendor and SDK review, since the app's existing SDKs may collect device IDs.
- SPG 601.07 (Responsible Use of Information Resources) applies in general to staff handling any collected data. Its text was not read this session.

### Gaps
- SPG 601.07, 601.12, 601.27, and DS-20 were not read in full.
- No single U-M policy specifically governing Google Analytics or cookies on umich.edu sites was found. Practice appears to be set unit by unit through privacy notices.
- The wording of U-M's "Technical Accessibility Guidelines," which presumably cite WCAG 2.1 or 2.2 AA, was not verified.

---

## 6. IRB: is review needed?

### Takeaway
No IRB review is needed if the data is used only for running and improving the service: program evaluation or quality improvement with no intent to produce generalizable knowledge. Review is needed if the team plans to publish, present externally, or otherwise use the data as research. The team should get a written HRPP or IRB-HSBS "Not Regulated" determination before collecting data if publication is a possibility.

### Cited Findings
- IRB-HSBS guidance: "Studies for internal management purposes (e.g., program evaluation, quality assurance, or quality improvement) are not research because the intent is not to provide generalizable knowledge but to apply findings only to the program or activity." [verified via search excerpt] — [IRB-HSBS SOPs (2020)](https://research-compliance.umich.edu/files/irbhsbssopsjuly2020revisedclean18-10-20pdfversionpdf); [IRB-HSBS SOP archive 2020–2025](https://hrpp.umich.edu/wp-content/uploads/sites/4/2025/06/IRBHSBS_SOP_Archive_2020_2025version.pd_.pdf)
- A 2014 HSBS determination put program evaluations and QI in the "not regulated" category. This is an older example. [verified via search excerpt] — [ORSP Operations Manual Part 4](https://orsp.umich.edu/operations-manual-part-4)
- IRBMED's QA/QI guidance says projects with "both research and QA/QI intents that include human participants are likely not eligible for a Not Regulated determination." [verified via search excerpt; Michigan Medicine IRB, may not carry over exactly to HSBS] — [IRBMED QA/QI guidance](https://az.research.umich.edu/medschool/guidance/quality-assurance-and-quality-improvement-qaqi-projects/)
- The HRPP Operations Manual Part 4, Section V covers who makes regulated or not-regulated determinations. The latest version (Nov 2025) was not read. — [HRPP Operations Manual](https://www.orsp.umich.edu/sites/default/files/resource-download/1-hrpp-operations-manual.pdf); [IRB-HSBS](https://hrpp.umich.edu/irb-health-sciences-and-behavioral-sciences-hsbs)
- Under the Common Rule, "research" means a systematic investigation "designed to develop or contribute to generalizable knowledge." [reg text, not re-fetched] — [45 CFR 46.102(l)](https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-A/part-46/subpart-A/section-46.102)

### Inferences
- Plan for intent at the start. If the team might ever publish (for example, a conference poster on usage), request a "Not Regulated" determination or IRB review *before* launch. Retroactive determinations are hard to get, and mixed intent may rule out "Not Regulated" status.
- Anonymous aggregate data supports an exempt or not-regulated outcome. Identified mental-health responses would be "sensitive identifiable human subject research" (High) if the project became research.

### Gaps
- The current HRPP Operations Manual wording and the eResearch process for requesting a Not Regulated determination were not read.

---

## 7. Who signs off at U-M (sign-off checklist)

### Takeaway
At least six offices are needed: OGC; ITS Information Assurance (Safe Computing), including the unit's Security Unit Liaison; the privacy office; ECRT for accessibility; HRPP/IRB if research is possible; and CAPS clinical leadership for the crisis-content and referral logic. Add Michigan Medicine Compliance and MHealthy if their content or systems are involved, Procurement if there is a vendor, and Michigan Marketing & Design for the brand. Several office names in the brief could not be checked against current U-M org charts.

### Cited Findings
- Information Assurance gives the determination for High or Restricted data. The Security Unit Liaison coordinates vendor review, and Procurement Services handles legal documents and vendor compliance. [verified] — [Safe Computing: Third Party Vendor Security & Compliance](https://safecomputing.umich.edu/protect-the-u/protect-your-unit/third-party-vendor-security-compliance)
- ECRT (Equity, Civil Rights and Title IX) enforces SPG 601.20 and handles exceptions, jointly with the VPIT-CIO. [verified] — [SPG 601.20](https://spg.umich.edu/policy/601.20)
- Privacy questions go to privacy@umich.edu. [verified via search snippet] — [U-M privacy presentation](https://docs.google.com/presentation/d/1H2vkqx2-XavI-gB062W5Dbhl8uelOPMT/htmlpresent)
- OGC publishes HIPAA guidance. [found, not read] — [ogc.umich.edu](https://ogc.umich.edu/?p=113)
- IRB-HSBS and HRPP make research determinations. [verified] — [hrpp.umich.edu](https://hrpp.umich.edu/irb-health-sciences-and-behavioral-sciences-hsbs)

### Inferences — sign-off checklist (for the writer to present)
| # | Office | What they sign off | Trigger |
|---|---|---|---|
| 1 | Office of the General Counsel | FERPA, HIPAA hybrid-entity, FTC HBNR, ADA/GINA, Mental Health Code, minors, FOIA, and duty-to-act positions; disclaimer and notice wording | Always |
| 2 | ITS Information Assurance (Safe Computing) + unit Security Unit Liaison | Data classification record; hosting on a service approved for that class (Sensitive Data Guide); security review | Always; IA determination needed if any data is High |
| 3 | Privacy office (privacy@umich.edu; confirm whether there is a named University Privacy Officer) | Quiz-specific privacy notice; no third-party trackers; retention | Always |
| 4 | Procurement Services + IA (DS-20 vendor assessment) | Contract security and privacy terms; reassessment if the vendor or data changes | Any vendor-hosted quiz, form, or analytics |
| 5 | ECRT + ITS accessibility team | SPG 601.20 compliance; WCAG 2.1 AA for web and app by Apr 26, 2027 | Always |
| 6 | HRPP / IRB-HSBS | "Not Regulated" determination or IRB review | Any chance of publication or research use |
| 7 | CAPS clinical leadership (and UHS for student health referrals) | Item wording, crisis messaging, the 988/CAPS crisis-line display, referral logic, no implied diagnosis | Always |
| 8 | Michigan Medicine Compliance / MHealthy / U-M HR (Benefits) | Whether MHealthy content or systems are in the HIPAA covered component; employee-data separation | If MHealthy content, branding, or data flows are used |
| 9 | Compliance office (University Audits/Compliance) | Cross-check against institutional compliance obligations | Confirm whether a central compliance office review is expected for this kind of project |
| 10 | Michigan Marketing & Design (Office of the VP for Communications) | Brand and logo use; wellbeing.umich.edu web standards | Before launch |
| 11 | Michigan app owner (ITS) | SDK and analytics inventory, app-store privacy labels, app accessibility | Before an app release |

### Gaps
- Not verified: whether U-M currently has a titled "University Privacy Officer" or "Chief Privacy Officer," and in which office; the exact current name of a central "Compliance Office"; whether Michigan Marketing & Design is the current name of the brand office; the owner of wellbeing.umich.edu.

---

## 8. Data-minimization defaults

### Takeaway
The safest design collects nothing identifiable. Score the quiz in the browser, show resources, and record at most anonymous aggregate counts. This keeps the data out of FERPA, HIPAA, ADA-inquiry, breach-law, FOIA, and duty-to-act exposure, and makes Low classification possible.

### Cited Findings
- U-M privacy best practice: "MINIMIZE DATA COLLECTION, PUBLISH A PRIVACY NOTICE, GIVE AND RESPECT CHOICE." [verified via search snippet] — [U-M privacy presentation](https://docs.google.com/presentation/d/1H2vkqx2-XavI-gB062W5Dbhl8uelOPMT/htmlpresent)
- U-M privacy statement: "use information only for the purpose for which it was collected" (Regents' Bylaw 14.07). [verified via search snippet] — [U-M Privacy Statement](https://umich.edu/about/privacy-statement/)
- Classification turns on identifiability. Identifiable health information is High, and data with no link to individuals can be Low. [verified] — [Examples by Level](https://safecomputing.umich.edu/protect-the-u/safely-use-sensitive-data/examples-by-level)
- The FTC HBNR's 2024 expansion targets health apps that share data with third parties, and the final rule requires PHR vendors to notify third-party service providers. That shows regulators' concern about tracker or SDK leakage. [verified] — [Covington Inside Privacy](https://www.insideprivacy.com/health-privacy/ftc-issues-final-rule-to-expand-scope-of-the-health-breach-notification-rule/)

### Inferences — recommended defaults
1. **No login.** No Weblogin or Michigan-app identity is attached to responses. A "save my results" option, if ever added, should be opt-in, store results only on the device (localStorage or in-app), and be reviewed separately.
2. **Client-side scoring.** Answers never leave the browser or device. The results page is rendered locally.
3. **No free-text fields.** Use only fixed-choice items. This avoids receiving disclosures of suicidal intent, abuse, or threats (see Q9).
4. **Aggregate-only analytics.** First-party, cookieless counters such as "quiz started," "quiz completed," and "resource link clicked" (by resource), with no answers, no scores, no IP storage, and no user or device IDs. Suppress small cells in any reporting broken down by population.
5. **No third-party trackers on sensitive pages.** No Google Analytics, Meta Pixel, ad tags, session replay, or embedded third-party widgets on the quiz or results views. No answers in URLs or query strings.
6. **Short retention.** Keep aggregate counters indefinitely if needed, but set server and web logs that capture IP addresses to the shortest retention that ITS allows, and exclude quiz paths where possible. Write the retention period in the privacy notice.
7. **Clear notice at the start.** Explain that the quiz is anonymous, that answers are not stored or sent to anyone, that it is not a diagnosis or emergency service, and give crisis numbers (988, CAPS, U-M police for emergencies). Link to the U-M privacy statement and a short quiz-specific notice.
8. **No data flow to clinical systems.** Referrals are links or phone numbers, with no pre-filled answers carried over.
9. **Separate employee and student paths, if needed,** with no employer reporting of individual results.
10. **Accessibility built in:** WCAG 2.1 AA, a keyboard-only path, compatibility with screen readers, and no time limits.

### Gaps
- U-M's own standard for web-server log retention was not found.

---

## 9. Duty to warn or duty to act if the university holds data showing suicidal intent

### Takeaway
Michigan's statutory duty to warn (MCL 330.1946) applies only to a *treating mental health professional* and to *threats of physical violence against a reasonably identifiable third person*. It does not cover self-harm, and it does not cover a non-clinical web quiz. The broader legal risk is a negligence or "special relationship" claim if the university *knew*, through stored identifiable data, that a specific student was at risk and did nothing. Not storing free-text or identifiable answers means the university never gains that knowledge. That reduces exposure, but it creates an ethical tension: a person in crisis cannot be reached unless they act on the resources shown.

### Cited Findings
- MCL 330.1946 is limited to a "mental health professional who is treating the patient," and to "a threat of physical violence against a reasonably identifiable third person" with apparent intent and ability. "Except as provided in this section, a mental health professional does not have a duty to warn a third person…or to protect the third person." [verified] — [MCL 330.1946](https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-330-1946)
- MCL 330.1748 *permits*, but does not require, disclosure without consent where there is "a compelling need for disclosure based upon a substantial probability of harm to the recipient or other individuals." [verified] — [MCL 330.1748](https://www.legislature.mi.gov/Laws/MCL?objectName=mcl-330-1748)
- FERPA's health-or-safety exception is permissive ("may disclose") and depends on an "articulable and significant threat." [reg text, not re-fetched] — [34 CFR 99.36](https://www.ecfr.gov/current/title-34/subtitle-A/part-99/subpart-D/section-99.36)
- HIPAA allows (but does not require) disclosure to prevent or lessen a serious and imminent threat to the health or safety of a person or the public. [reg text, not re-fetched] — [45 CFR 164.512(j)](https://www.ecfr.gov/current/title-45/subtitle-A/subchapter-C/part-164/subpart-E/section-164.512)

### Inferences
- Questions for counsel: (a) Does any Michigan case law impose a university duty to prevent student suicide based on institutional knowledge? Courts elsewhere have split, for example the 2018 Massachusetts SJC decision *Nguyen v. MIT*, which recognized a limited duty when the university has actual knowledge. This session did not check Michigan cases. (b) If an anonymous quiz holds no identifiable data, is there any duty to act at all? Presumably not, since there is no one identifiable to act toward.
- Why no free-text reduces exposure: free-text is the main way a specific statement of intent ("I plan to…") could reach university servers. Once stored and linked to an identity, it creates actual knowledge, raises duty-to-act and mandated-reporting questions, and creates a High-classification record that may need monitoring (who reads it, and how fast?). An unmonitored inbox of crisis disclosures is the worst case, both legally and ethically.
- Ethical tension to state plainly: anonymity and no storage mean the university cannot reach out to someone at acute risk. The mitigation is design: when high-risk answers are selected, show 988, CAPS 24/7 lines, and emergency options right away and prominently on the device, with one-tap call or text. CAPS clinical leadership should approve the trigger logic and wording. Any future "request a follow-up contact" feature should be a separate, explicit, opt-in path to a staffed clinical service with its own review.
- Mandated reporting of child abuse (MCL 722.623) also depends on knowledge. Fixed-choice, non-stored answers avoid receiving reportable disclosures from minors. [MCL 722.623 not fetched; inference]

### Gaps
- No Michigan appellate case law on university duty to prevent suicide was checked.
- NACUA and EDUCAUSE analyses were not reached within the tool budget.
