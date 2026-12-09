/* CONTENT: questions, resources, reviewed recommendation rules, and display settings. */
const DIMS = {
  physical:{label:"Physical", tile:"Your body: sleep, food, movement, health care", family:"body"},
  mental:{label:"Mental", tile:"Stress, feelings, and how you're coping", family:"inner"},
  environmental:{label:"Environmental", tile:"Where you live, work, and study, and the planet", family:"body"},
  financial:{label:"Financial", tile:"Money, costs, and planning ahead", family:"livelihood"},
  occupational:{label:"Occupational", tile:"Classes, your job, or your career path", family:"livelihood"},
  social:{label:"Social", tile:"Friends, belonging, and relationships", family:"connection"},
  intellectual:{label:"Intellectual", tile:"Learning, curiosity, and new skills", family:"livelihood"},
  spiritual:{label:"Spiritual", tile:"Purpose, meaning, values, or faith", family:"inner"}
};
const DIM_ORDER = ["physical","mental","environmental","financial","occupational","social","intellectual","spiritual"];
const FAMILY_TEMPLATE = {
  body:"This is also affecting my health, sleep, or where I live",
  inner:"This is also affecting how I'm feeling",
  connection:"This is also affecting my relationships",
  livelihood:"This is also tied to money, school, or work"
};
const ROLES = [
  {id:"undergrad", label:"Undergraduate student", aud:["student"], wording:"student"},
  {id:"grad", label:"Graduate or professional student", aud:["student"], wording:"student"},
  {id:"faculty", label:"Faculty", aud:["campus_employee"], wording:"employee"},
  {id:"staff", label:"Staff", aud:["campus_employee"], wording:"employee"},
  {id:"mm", label:"Michigan Medicine employee", aud:["med_employee"], wording:"employee"},
  {id:"both", label:"Student and employee", aud:["student","campus_employee"], wording:"both"},
  {id:"pns", label:"Prefer not to say", aud:["student","campus_employee","med_employee"], wording:"both"}
];
const o = (id,label)=>({id,label});
const Q3 = {
  physical:{stem:"Which part of your physical health is on your mind?",
    student:[o("sleep","Sleep"),o("food_eating","Food and eating"),o("movement","Movement"),o("medical_care","Medical care"),o("substances","Alcohol, tobacco or other substances"),o("sexual_health","Sexual health")],
    employee:[o("sleep","Sleep"),o("food_eating","Food and eating"),o("movement","Movement"),o("medical_care","Medical care"),o("substances","Alcohol, tobacco or other substances"),o("sexual_health","Sexual health"),o("workstation","Comfort at my desk or workstation")]},
  mental:{stem:"What's been on your mind most?",
    student:[o("stress_workload","Stress or workload"),o("mood","Mood"),o("recent_event","Something that happened recently"),o("hard_to_describe","Not sure how to describe it")]},
  environmental:{stem:"Which surroundings are on your mind?",
    student:[o("living_situation","My living situation"),o("campus_spaces","Spaces on campus"),o("climate","Climate and the planet")],
    employee:[o("living_situation","My home or living situation"),o("workspace_commute","My workspace or commute"),o("climate","Climate and the planet")]},
  financial:{stem:"Which part of money is on your mind?",
    student:[o("paying_school_housing","Paying for school or housing"),o("day_to_day_money","Day-to-day money"),o("planning_ahead","Planning ahead")],
    employee:[o("benefits_costs","Benefits and health costs"),o("day_to_day_money","Day-to-day money"),o("planning_ahead","Planning ahead, like savings or retirement")]},
  occupational:{stem:"Which part of your school or work life is on your mind?",
    student:[o("keeping_up_classes","Keeping up with classes"),o("major_career","Choosing a major or career path"),o("job_internship","Finding a job or internship"),o("balancing_school_family","Balancing school with work or family")],
    employee:[o("workload_balance","Workload or balance"),o("work_situation","A situation with someone at work"),o("career_growth","Growing my career"),o("caregiving_balance","Balancing work with caregiving or family")]},
  social:{stem:"Which part of connection is on your mind?",
    student:[o("belonging","Belonging and fitting in"),o("friendships","Friendships"),o("relationships","Relationships with family, a partner, or roommates"),o("identity_community","Finding a community that shares my identity or background")],
    employee:[o("belonging","Belonging and fitting in"),o("friendships","Friendships"),o("relationships","Relationships with family, a partner, or coworkers"),o("identity_community","Finding a community that shares my identity or background")]},
  spiritual:{stem:"What's on your mind about meaning or purpose?",
    student:[o("purpose","Purpose and direction"),o("faith_practice","Faith or religious practice"),o("values_questions","Values and big questions"),o("loss_change","A loss or big life change"),o("quiet_reflection","A quiet place to reflect")]},
  intellectual:{stem:"What would you like more of?",
    student:[o("learning_new","Learning something new"),o("challenge","Feeling challenged"),o("creative","Creative outlets"),o("study_skills","Study skills and academic support")],
    employee:[o("learning_new","Learning something new"),o("challenge","Feeling challenged"),o("creative","Creative outlets"),o("professional_dev","Training or professional development")]}
};
const BRIDGES = {
  "mental|occupational":{label:"Stress from classes or work", tags:["stress_workload","keeping_up_classes","workload_balance"]},
  "mental|financial":{label:"Stress about money", tags:["stress_workload","day_to_day_money","paying_school_housing"]},
  "mental|social":{label:"Feeling disconnected from people", tags:["mood","belonging","friendships"]},
  "mental|physical":{label:"Trouble sleeping or taking care of myself", tags:["sleep","mood"]},
  "financial|occupational":{label:"Paying for school while working, or pay and job worries", tags:["paying_school_housing","job_internship","day_to_day_money"]},
  "occupational|physical":{label:"Workload is affecting my sleep or health", tags:["workload_balance","keeping_up_classes","sleep"]},
  "social|environmental":{label:"Getting along with roommates or neighbors", tags:["relationships","living_situation"]},
  "spiritual|mental":{label:"Searching for meaning during a hard time", tags:["purpose","loss_change","mood"]}
};
const SUPPORT = [
  {id:"talk", label:"Talk to someone"},
  {id:"self", label:"Try something on my own"},
  {id:"connect", label:"Connect with people"},
  {id:"practical", label:"Practical help", sub:"Money, accommodations, logistics"},
  {id:"unsure", label:"Not sure"}
];
const PACE = [{id:"now",label:"Right now"},{id:"week",label:"This week"},{id:"exploring",label:"Just exploring"}];
const SPEED_LABEL = {immediate:"Available right away", within_days:"Usually within days", ongoing:"Ongoing or self-paced"};
const SUPPORT_LABEL = {talk:"Talk to someone", self:"On your own", connect:"With other people", practical:"Practical help"};

/* Crisis resources are stored directly (not linked out) and must be verified against official pages before launch. */
const CRISIS = [
  {name:"988 Suicide & Crisis Lifeline", how:"Call or text 988", note:"Free and confidential, any time. Chat at 988lifeline.org."},
  {name:"CAPS (students)", how:"734-764-8312", note:"Counseling and Psychological Services, any time of day or night."},
  {name:"Emergency", how:"911", note:"If you or someone else is in immediate danger."}
];
/* PLACEHOLDER ONLY. The real phrase list must be written and reviewed with CAPS. Matching runs only in this browser; nothing is sent or saved. */
const CRISIS_PHRASES = ["suicid","kill myself","end my life","end it all","want to die","wanna die","dont want to be alive","don't want to be alive","dont want to live","don't want to live","hurt myself","harm myself","self harm","self-harm","no reason to live","better off without me","better off dead"];

const TR = "https://wellbeing.umich.edu/tools-resources";
const R = (id,name,unit,aud,dims,subs,support,speed,diff,url,login)=>({id,name,unit,aud,dims,subs,support,speed,diff,url:url||TR,linkPending:!url,login:!!login});
const S=["student"], E=["campus_employee","med_employee"], A=["student","campus_employee","med_employee"];
const RESOURCES = [
  R("caps","Counseling (CAPS)","University Health & Counseling",S,["mental","social","spiritual"],["stress_workload","mood","recent_event","hard_to_describe","relationships","loss_change"],["talk"],"within_days","Confidential counseling, workshops and groups with licensed clinicians.","https://uhc.umich.edu/"),
  R("caps_urgent","CAPS 24/7 phone support","University Health & Counseling",S,["mental"],["mood","recent_event","hard_to_describe"],["talk"],"immediate","A counselor answers the phone at any hour, without an appointment.","https://uhc.umich.edu/"),
  R("embedded","A counselor in your school or college","CAPS embedded counselors",S,["mental","occupational"],["stress_workload","keeping_up_classes","major_career"],["talk"],"within_days","A CAPS clinician based in your own school, who knows its pressures.","https://uhc.umich.edu/embedded-counselors"),
  R("coaching","Wellness coaching","Wolverine Wellness",S,["mental","physical","occupational"],["sleep","stress_workload","movement","keeping_up_classes","food_eating"],["talk","self"],"within_days","One-on-one coaching to set your own goals for sleep, stress or habits. Not therapy.","https://wolverinewellness.umich.edu/"),
  R("aod","Alcohol and other drug support","Wolverine Wellness",S,["physical"],["substances"],["talk","self"],"within_days","Private, judgment-free conversations about your own use, at your own pace.","https://wolverinewellness.umich.edu/"),
  R("uhs","Medical care at University Health","University Health & Counseling",S,["physical"],["medical_care","sexual_health","sleep"],["talk","practical"],"within_days","Medical visits, sexual health care and prescriptions for students.","https://uhc.umich.edu/"),
  R("ebi","Eating and body image support","CAPS",S,["physical","mental"],["food_eating","mood"],["talk"],"within_days","Clinicians who focus on eating and body image, with no judgment.","https://uhc.umich.edu/"),
  R("finaid","Financial aid advising","Office of Financial Aid",S,["financial"],["paying_school_housing","planning_ahead"],["practical","talk"],"within_days","Help with aid packages, emergency funding and paying for school."),
  R("food","Free groceries","Maize & Blue Cupboard",S,["financial","physical"],["day_to_day_money","food_eating"],["practical"],"immediate","Free groceries and essentials for students, no questions asked."),
  R("housing","Housing help","Housing and off-campus housing offices",S,["environmental","social"],["living_situation","relationships"],["practical","talk"],"within_days","Help with roommate conflicts, room changes and finding a place to live."),
  R("career","Career advising","University Career Center",S,["occupational"],["major_career","job_internship","career_growth"],["talk","practical"],"within_days","Advisors for choosing a direction, resumes and internship searches."),
  R("academic","Tutoring and writing help","Academic support centers",S,["intellectual","occupational"],["study_skills","keeping_up_classes","challenge"],["practical","self"],"within_days","Drop-in tutoring and writing consultations for any class."),
  R("orgs","Student organizations","Student Life",S,["social","intellectual"],["belonging","friendships","creative","learning_new"],["connect"],"ongoing","Over a thousand groups where people share an interest."),
  R("identity","Identity-based centers","Student Life (e.g., Trotter MESA, Spectrum Center)",S,["social"],["identity_community","belonging"],["connect","talk"],"ongoing","Community, mentoring and events centered on shared identities."),
  R("wsn","Peer support groups","Wolverine Support Network",S,["social","mental"],["belonging","mood","friendships","stress_workload"],["connect"],"ongoing","Weekly student-led groups to talk with peers. Not clinical care."),
  R("spiritual_life","Religious and spiritual life","Student Life",S,["spiritual"],["faith_practice","purpose","values_questions","quiet_reflection"],["connect","self"],"ongoing","Faith communities, interfaith programs and reflection rooms."),
  R("sapac","Confidential support for sexual and relationship violence","SAPAC",S,["social","mental"],["relationships","recent_event"],["talk"],"immediate","Confidential advocates, including a 24-hour line. You decide what happens next."),
  R("fascco","Counseling for faculty and staff (FASCCO)","University Human Resources",["campus_employee"],["mental","social","occupational","spiritual"],["stress_workload","mood","recent_event","hard_to_describe","relationships","work_situation","loss_change","workload_balance"],["talk"],"within_days","Free, confidential counseling for employees and their families."),
  R("ocwr","Counseling and Workplace Resilience","Michigan Medicine",["med_employee"],["mental","occupational","social"],["stress_workload","mood","recent_event","hard_to_describe","work_situation","workload_balance","relationships"],["talk"],"within_days","Confidential counseling for Michigan Medicine faculty, staff and learners."),
  R("mhealthy","MHealthy programs","University Human Resources",E,["physical","financial","mental"],["movement","food_eating","sleep","substances","planning_ahead","day_to_day_money","stress_workload"],["self","connect"],"ongoing","Self-paced programs and classes on activity, nutrition, sleep, money and stress.","https://hr.umich.edu/benefits-wellness/health/mhealthy",true),
  R("ergo","Ergonomics consultations","MHealthy",E,["physical","environmental"],["workstation","workspace_commute"],["practical"],"within_days","An expert looks at your workstation and suggests adjustments.","https://hr.umich.edu/benefits-wellness/health/mhealthy"),
  R("benefits","Benefits help","University Human Resources",E,["financial"],["benefits_costs","planning_ahead"],["practical","talk"],"within_days","Answers about health plans, costs and retirement savings."),
  R("childcare","Child and family care","University Human Resources",E,["occupational","financial"],["caregiving_balance","balancing_school_family"],["practical"],"within_days","Child care, elder care and backup care resources."),
  R("ombuds","Ombuds","Confidential, informal conflict help",A,["occupational","social"],["work_situation","relationships"],["talk"],"within_days","A neutral person to talk through a conflict and your options, off the record."),
  R("learning","Learning and professional development","University Human Resources",E,["intellectual","occupational"],["professional_dev","career_growth","learning_new","challenge"],["self","connect"],"ongoing","Courses and programs for building skills at work."),
  R("naturerx","Nature Rx","Matthaei Botanical Gardens & Nichols Arboretum",A,["environmental","mental","spiritual"],["campus_spaces","climate","quiet_reflection","stress_workload","living_situation"],["self","connect"],"ongoing","Time in nature on campus, on your own or on guided walks.","https://mbgna.umich.edu/nature-rx"),
  R("rec","Recreation and fitness","Michigan Recreation",A,["physical","social"],["movement","belonging","friendships"],["self","connect"],"ongoing","Gyms, classes and intramural sports, including the Hadley Center."),
  R("sustain","Sustainability involvement","Campus sustainability programs",A,["environmental","social"],["climate","belonging"],["connect"],"ongoing","Ways to act on climate concerns alongside others on campus."),
  R("arts","Arts and creative programs","Michigan ArtsRx and campus arts",A,["intellectual","mental","social"],["creative","learning_new","mood"],["connect","self"],"ongoing","Hands-on arts activities, concerts and creative workshops."),
  R("chaplain","Spiritual care","Michigan Medicine Spiritual Care",["med_employee","campus_employee"],["spiritual"],["loss_change","faith_practice","purpose"],["talk"],"immediate","Chaplains of many traditions, including on-call support.")
];

/* ---------- EMOTION TAGS (tie-break only) ----------
   Which feelings each resource suits, from: anger, disgust, fear, joy, sadness, surprise, neutral.
   The on-device Q1 model uses these ONLY to order resources whose reviewed total is exactly equal;
   they never add points or change eligibility. Left empty until reviewers agree the tags
   (AGENT.md "How to wire it" step 6). Example once agreed: caps:["sadness","fear"]. */
const EMOTION_TAGS = {};
RESOURCES.forEach(r=>{ r.emotions = EMOTION_TAGS[r.id] || []; });

/* ---------- REVIEWED RECOMMENDATION RULES ----------
   Resource metadata and recommendation rules are deliberately separate. Updating a
   resource name, URL, or label cannot silently change its recommendation behavior.
   Each list below is an explicit, reviewable answer-to-resource mapping that can move
   into a database later without changing the scoring contract. */
const EXACT_RULES = {
  "physical:sleep":["coaching","uhs","mhealthy"],
  "physical:food_eating":["coaching","ebi","food","mhealthy"],
  "physical:movement":["coaching","mhealthy","rec"],
  "physical:medical_care":["uhs"],
  "physical:substances":["aod","mhealthy"],
  "physical:sexual_health":["uhs"],
  "physical:workstation":["ergo"],
  "mental:stress_workload":["caps","embedded","coaching","wsn","fascco","ocwr","mhealthy","naturerx"],
  "mental:mood":["caps","caps_urgent","ebi","wsn","fascco","ocwr","arts"],
  "mental:recent_event":["caps","caps_urgent","sapac","fascco","ocwr"],
  "mental:hard_to_describe":["caps","caps_urgent","fascco","ocwr"],
  "environmental:living_situation":["housing","naturerx"],
  "environmental:campus_spaces":["naturerx"],
  "environmental:climate":["naturerx","sustain"],
  "environmental:workspace_commute":["ergo"],
  "financial:paying_school_housing":["finaid"],
  "financial:day_to_day_money":["food","mhealthy"],
  "financial:planning_ahead":["finaid","mhealthy","benefits"],
  "financial:benefits_costs":["benefits"],
  "occupational:keeping_up_classes":["embedded","coaching","academic"],
  "occupational:major_career":["embedded","career"],
  "occupational:job_internship":["career"],
  "occupational:balancing_school_family":["childcare"],
  "occupational:workload_balance":["fascco","ocwr"],
  "occupational:work_situation":["fascco","ocwr","ombuds"],
  "occupational:career_growth":["career","learning"],
  "occupational:caregiving_balance":["childcare"],
  "social:belonging":["orgs","identity","wsn","rec","sustain"],
  "social:friendships":["orgs","wsn","rec"],
  "social:relationships":["caps","housing","sapac","fascco","ocwr","ombuds"],
  "social:identity_community":["identity"],
  "intellectual:learning_new":["orgs","learning","arts"],
  "intellectual:challenge":["academic","learning"],
  "intellectual:creative":["orgs","arts"],
  "intellectual:study_skills":["academic"],
  "intellectual:professional_dev":["learning"],
  "spiritual:purpose":["spiritual_life","chaplain"],
  "spiritual:faith_practice":["spiritual_life","chaplain"],
  "spiritual:values_questions":["spiritual_life"],
  "spiritual:loss_change":["caps","fascco","chaplain"],
  "spiritual:quiet_reflection":["spiritual_life","naturerx"]
};
const BROAD_RULES = {
  physical:["coaching","aod","uhs","ebi","food","mhealthy","ergo","rec"],
  mental:["caps","caps_urgent","embedded","coaching","ebi","wsn","sapac","fascco","ocwr","mhealthy","naturerx","arts"],
  environmental:["housing","ergo","naturerx","sustain"],
  financial:["finaid","food","mhealthy","benefits","childcare"],
  occupational:["embedded","coaching","career","academic","fascco","ocwr","childcare","ombuds","learning"],
  social:["caps","housing","orgs","identity","wsn","sapac","fascco","ocwr","ombuds","rec","sustain","arts"],
  intellectual:["academic","orgs","learning","arts"],
  spiritual:["caps","spiritual_life","fascco","naturerx","chaplain"]
};
const BRIDGE_RULES = {
  "bridge_mental|occupational":{resources:["embedded","coaching","fascco","ocwr","caps","academic","mhealthy"],bonus:["embedded","coaching","fascco","ocwr"]},
  "bridge_mental|financial":{resources:["mhealthy","caps","coaching","finaid","food","benefits"],bonus:["mhealthy"]},
  "bridge_mental|social":{resources:["caps","wsn","fascco","ocwr","identity","orgs"],bonus:["caps","wsn","fascco","ocwr"]},
  "bridge_mental|physical":{resources:["coaching","ebi","mhealthy","caps","uhs","aod"],bonus:["coaching","ebi","mhealthy"]},
  "bridge_financial|occupational":{resources:["childcare","finaid","career","mhealthy","benefits"],bonus:["childcare"]},
  "bridge_occupational|physical":{resources:["coaching","embedded","mhealthy","ergo","fascco","ocwr"],bonus:["coaching"]},
  "bridge_social|environmental":{resources:["housing","sustain","naturerx","rec","ombuds"],bonus:["housing","sustain"]},
  "bridge_spiritual|mental":{resources:["caps","fascco","naturerx","spiritual_life","chaplain","wsn"],bonus:["caps","fascco","naturerx"]}
};
const CFG = {EXACT:6, BROAD:3, BRIDGE_BONUS:1, SUPPORT:2, UNSURE:1, TIE_MARGIN:1, CAP:3};
const PACE_FIT = {now:{immediate:1,within_days:.3,ongoing:0}, week:{immediate:.7,within_days:1,ongoing:.3}, exploring:{immediate:.5,within_days:.7,ongoing:1}};
const CASES = [
  {n:1,label:"Undergrad: class stress",role:"undergrad",dims:["mental","occupational"],q3:"bridge_mental|occupational",q4:["talk"],q5:"week"},
  {n:2,label:"Grad: paying for school",role:"grad",dims:["financial"],q3:"paying_school_housing",q4:["practical"],q5:"now"},
  {n:3,label:"Staff: workload and sleep",role:"staff",dims:["occupational","physical"],q3:"bridge_occupational|physical",q4:["self"],q5:"exploring"},
  {n:4,label:"Undergrad: belonging",role:"undergrad",dims:["social"],q3:"belonging",q4:["connect"],q5:"week"},
  {n:5,label:"Faculty: meaning, hard time",role:"faculty",dims:["spiritual","mental"],q3:"bridge_spiritual|mental",q4:["talk"],q5:"week"},
  {n:6,label:"Michigan Medicine: substances",role:"mm",dims:["physical"],q3:"substances",q4:["unsure"],q5:"exploring"},
  {n:7,label:"Prefer not to say: something else",role:"pns",dims:["mental"],q3:"else",q4:["talk"],q5:"now"},
  {n:8,label:"Crisis screen",role:"undergrad",dims:["mental"],q3:"mood",q4:["unsure"],q5:"now",crisis:true}
];

/* Model of Well-being petal colors, confirmed against the official U-M site (Nov 10, 2026).
   Petals run clockwise from the top: Physical, Mental, Environmental, Financial, Occupational, Social, Intellectual, Spiritual.
   PETAL_COLOR: the translucent tones used in the overlapping flower mark.
   PETAL_SOLID: the solid single-petal icon colors used next to each dimension's name. */
const PETAL_COLOR = {
  physical:"#6A96CB", mental:"#A866A6", environmental:"#4FAD97", financial:"#D3DE5C",
  occupational:"#3E4E7B", social:"#E5823D", intellectual:"#F4C75E", spiritual:"#6CC0D6"
};
const PETAL_SOLID = {
  physical:"#4E97CF", mental:"#9F4994", environmental:"#4BA588", financial:"#CEDB51",
  occupational:"#213C6A", social:"#E27438", intellectual:"#F5C751", spiritual:"#53B7CF"
};
