###Non-generative Text Classification for Short Answer Detection

Currently, the University of Michigan already provides large-course wellness check-ins with targeted referrals, optional Aiberry mental wellness screenings, and the searchable Mental Health Continuum of Care [1-3]]. A short-answer classifier would extend the methodology to translate students’ descriptions of their concerns into the correct campus resources. The untested hypothesis remains the improved referral relevance and navigation efficiency.

**Proposed Architecture**

With the survey, a text convolutional neural network (CNN) trained with online data as well as Ann Arbor specific data for testing would assign short survey responses to predefined support categories. CNN-based sentence classification is an established method. Defined categories include actionable needs, including sleep, academic stress, social connection, and basic needs. A proposed “temperature” score detected from the CNN will become validation against their multiple choice answer selection, validating alongside self-report. This will not be treated as a diagnosis or clinical risk estimate. 

**Safety and Governance**

A CNN configured for classification differs from a generative large language model (LLM) in its output
function. Restricting outputs to approved labels, links, and fixed text excludes generated counseling
advice. This restriction does not eliminate misclassification, missed distress, demographic bias, or privacy
risks. The relevant distinction is classification versus generation, rather than autonomous “self-thinking.”
Generative retrieval-augmented generation (RAG) is unnecessary for the initial pilot; retrieval without
generation can return approved resources.

Low-confidence predictions should default to the resource directory. Urgent-help access must remain
available independently of model output; any crisis-language response should use clinician-reviewed, fixed content without implying reliable crisis detection or human monitoring. Prefer on-device inference without raw-response retention, and audit logs, analytics, and URLs for disclosure. Training data require
appropriate authorization and consent; live responses should not automatically enter training. U-M
restricts sensitive data in unapproved external AI services.[5] The BetterHelp enforcement action illustrates privacy risks independent of model architecture. [6]

**References**

[1] University of Michigan. Large-course Wellness Check-ins.
[2] University Health & Counseling. Student Screenings & Resources.
[3] University of Michigan. Mental Health Continuum of Care.
[4] Kim, Y. (2014). Convolutional Neural Networks for Sentence Classification. EMNLP, 1746-1751.
[5] University of Michigan. Artificial Intelligence and U-M Data.
[6] Federal Trade Commission. (2023). BetterHelp, Inc.: Final Decision and Order.

