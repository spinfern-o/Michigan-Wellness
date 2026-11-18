const app = document.querySelector('#app');
const urgentDialog = document.querySelector('#urgent-dialog');

const icons = {
  heart: '<svg viewBox="0 0 24 24"><path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1.1-1.1a5.5 5.5 0 0 0-7.8 7.8l1.1 1.1L12 21l7.8-7.5 1.1-1.1a5.5 5.5 0 0 0-.1-7.8Z"/></svg>',
  move: '<svg viewBox="0 0 24 24"><path d="m5 9-3 3 3 3m14-6 3 3-3 3M9 5l3-3 3 3m-6 14 3 3 3-3M2 12h20M12 2v20"/></svg>',
  moon: '<svg viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3 7 7 0 0 0 21 12.8Z"/></svg>',
  people: '<svg viewBox="0 0 24 24"><path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2m7-10a4 4 0 1 0 0-8 4 4 0 0 0 0 8Zm13 10v-2a4 4 0 0 0-3-3.9m0-12a4 4 0 0 1 0 7.75"/></svg>',
  balance: '<svg viewBox="0 0 24 24"><path d="M12 3v18M5 7h14M5 7l-3 6h6L5 7Zm14 0-3 6h6l-3-6ZM8 21h8"/></svg>',
  compass: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="m15.2 8.8-2 4.4-4.4 2 2-4.4 4.4-2Z"/></svg>',
  chat: '<svg viewBox="0 0 24 24"><path d="M21 15a4 4 0 0 1-4 4H8l-5 3V7a4 4 0 0 1 4-4h10a4 4 0 0 1 4 4v8Z"/></svg>',
  self: '<svg viewBox="0 0 24 24"><path d="M12 22a9 9 0 1 0-9-9c0 2 .7 3.9 1.8 5.4L4 22l3.7-1a9 9 0 0 0 4.3 1Z"/><path d="M8 13h.01M12 13h.01M16 13h.01"/></svg>',
  group: '<svg viewBox="0 0 24 24"><circle cx="9" cy="8" r="3"/><path d="M3 21v-2a5 5 0 0 1 5-5h2a5 5 0 0 1 5 5v2m1-14a3 3 0 0 1 0 6m2 2a4 4 0 0 1 3 4v2"/></svg>',
  gym: '<svg viewBox="0 0 24 24"><path d="M6 7v10m12-10v10M3 9v6m18-6v6M6 12h12M1 12h2m18 0h2"/></svg>',
  class: '<svg viewBox="0 0 24 24"><path d="M4 19V8m16 11V8M2 5h20v3H2zM2 19h20v3H2zM8 12h8m-4-4v11"/></svg>',
  outdoors: '<svg viewBox="0 0 24 24"><path d="m3 20 6-10 4 6 2-3 6 7H3Z"/><path d="M16 8a3 3 0 1 0 0-6 3 3 0 0 0 0 6Z"/></svg>',
  habit: '<svg viewBox="0 0 24 24"><path d="M4 5h16v15H4zM8 2v6m8-6v6M4 10h16m-12 4h3m2 0h3m-8 3h3"/></svg>',
  quiet: '<svg viewBox="0 0 24 24"><path d="M4 14a8 8 0 0 1 16 0M3 18h18M7 22h10"/><path d="M12 6V2m-7 6L2 5m17 3 3-3"/></svg>',
  health: '<svg viewBox="0 0 24 24"><path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1.1-1.1a5.5 5.5 0 0 0-7.8 7.8L12 21l8.9-8.6a5.5 5.5 0 0 0-.1-7.8Z"/><path d="M8 12h2l1-2 2 4 1-2h2"/></svg>',
  identity: '<svg viewBox="0 0 24 24"><circle cx="12" cy="8" r="4"/><path d="M4 21a8 8 0 0 1 16 0"/><path d="m18 4 1-1m1 4h2M4 4 3 3M2 7h2"/></svg>',
  practical: '<svg viewBox="0 0 24 24"><path d="M9 5V3h6v2m-9 0h12a2 2 0 0 1 2 2v13H4V7a2 2 0 0 1 2-2Z"/><path d="M4 11h16M9 15h6"/></svg>',
  clock: '<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>',
  calendar: '<svg viewBox="0 0 24 24"><path d="M4 5h16v16H4zM8 2v6m8-6v6M4 10h16"/></svg>',
  explore: '<svg viewBox="0 0 24 24"><path d="M12 2v3m0 14v3M4.9 4.9 7 7m10 10 2.1 2.1M2 12h3m14 0h3M4.9 19.1 7 17m10-10 2.1-2.1"/><circle cx="12" cy="12" r="4"/></svg>',
  alert: '<svg viewBox="0 0 24 24"><path d="M12 9v4m0 4h.01M10.3 3.7 2.5 17.2A2 2 0 0 0 4.2 20h15.6a2 2 0 0 0 1.7-2.8L13.7 3.7a2 2 0 0 0-3.4 0Z"/></svg>',
  person: '<svg viewBox="0 0 24 24"><circle cx="12" cy="7" r="4"/><path d="M4 22a8 8 0 0 1 16 0"/></svg>'
};

const roles = [
  { id: 'undergrad', title: 'Undergraduate student', subtitle: 'Ann Arbor campus', icon: 'person' },
  { id: 'graduate', title: 'Graduate or professional student', subtitle: 'Ann Arbor campus', icon: 'person' },
  { id: 'faculty', title: 'Faculty', subtitle: 'Campus employee resources', icon: 'person' },
  { id: 'staff', title: 'Staff', subtitle: 'Campus employee resources', icon: 'person' },
  { id: 'medicine', title: 'Michigan Medicine employee', subtitle: 'Employee and workplace resources', icon: 'health' },
  { id: 'student_employee', title: 'Student and employee', subtitle: 'Show both resource paths', icon: 'people' },
  { id: 'prefer', title: 'Prefer not to say', subtitle: 'Show the broadest set of options', icon: 'compass' }
];

const dimensions = [
  { id:'physical', title:'Physical', subtitle:'Caring for your body, health, sleep, food and movement', icon:'move' },
  { id:'mental', title:'Mental', subtitle:'Thoughts, feelings, stress and emotional well-being', icon:'heart' },
  { id:'environmental', title:'Environmental', subtitle:'The spaces and surroundings where you live and learn', icon:'outdoors' },
  { id:'financial', title:'Financial', subtitle:'Money, basic needs and planning ahead', icon:'practical' },
  { id:'occupational', title:'Occupational', subtitle:'School, work, purpose and day-to-day responsibilities', icon:'balance' },
  { id:'social', title:'Social', subtitle:'Relationships, community and belonging', icon:'people' },
  { id:'intellectual', title:'Intellectual', subtitle:'Learning, curiosity, creativity and growth', icon:'class' },
  { id:'spiritual', title:'Spiritual', subtitle:'Meaning, values, reflection and belief', icon:'compass' }
];

const followUps = {
  financial: { title:'Which part feels closest?', options:[['housing','Paying for school or housing'],['daily','Day-to-day money'],['planning','Planning ahead']] },
  physical: { title:'Which part feels closest?', options:[['sleep','Sleep'],['food','Food and eating'],['movement','Movement'],['medical','Medical care'],['substances','Alcohol, tobacco or other substances'],['sexual','Sexual health']] },
  environmental: { title:'Which part feels closest?', options:[['living','My living situation'],['campus','Spaces on campus'],['climate','Climate and the planet']] },
  mental: { title:'Which part feels closest?', options:[['stress','Stress or workload'],['mood','Mood'],['recent','Something that happened recently'],['describe','Not sure how to describe it']] },
  social: { title:'Which part feels closest?', options:[['community','Finding community'],['support','Feeling understood or supported'],['belonging','Belonging and identity']] },
  occupational: { title:'Which part feels closest?', options:[['workload','School or work responsibilities'],['direction','Finding direction or purpose'],['workplace','A workplace or team situation']] },
  intellectual: { title:'Which part feels closest?', options:[['learning','Learning or study habits'],['creativity','Curiosity or creativity'],['direction','Finding a direction for growth']] },
  spiritual: { title:'Which part feels closest?', options:[['purpose','Meaning or purpose'],['values','Beliefs or values'],['community','Reflection or spiritual community']] }
};

const supportOptions = [
  { id:'talk', title:'Talk to someone', subtitle:'A one-on-one conversation', icon:'chat' },
  { id:'self', title:'Try something on my own', subtitle:'A self-guided resource or quiet reset', icon:'self' },
  { id:'connect', title:'Connect with people', subtitle:'A group, community or shared activity', icon:'group' },
  { id:'practical', title:'Practical help', subtitle:'Help with a concrete next step', icon:'practical' },
  { id:'notsure', title:'Not sure', subtitle:'Show a broad place to begin', icon:'compass' }
];

const timingOptions = [
  { id: 'now', title: 'Right now', subtitle: 'I would like an option I can use now', icon: 'clock' },
  { id: 'week', title: 'This week', subtitle: 'I am ready to take a next step soon', icon: 'calendar' },
  { id: 'exploring', title: 'Just exploring', subtitle: 'I want to understand what is available', icon: 'explore' }
];

const dimensionLabels = {
  physical: 'Physical', mental: 'Mental', environmental: 'Environmental', financial: 'Financial',
  occupational: 'Occupational', social: 'Social', intellectual: 'Intellectual', spiritual: 'Spiritual'
};

const resources = [
  { id:'caps', name:'Counseling & Psychological Services (CAPS)', short:'CAPS', description:'Student-focused counseling, groups, workshops, urgent support and referrals for currently enrolled U-M students.', action:'Visit CAPS', url:'https://uhc.umich.edu/counseling-psychological-services', audience:['student'], dimensions:['mental','social'], needs:['stress','balance','unsure'], support:['talk','coaching','academic','navigator','health'], speed:'week', tags:['Students','Confidential','Professional support'] },
  { id:'fascco', name:'Faculty and Staff Counseling and Consultation Office', short:'FASCCO', description:'Confidential counseling, coaching and consultation for faculty and staff on campus, including personal and work-related concerns.', action:'Explore FASCCO', url:'https://hr.umich.edu/benefits-wellness/health-well-being/mental-emotional-health/mental-health-counseling-consultation-services/faculty-staff-counseling-consultation-office', audience:['employee'], dimensions:['mental','occupational','social'], needs:['stress','balance','connection','unsure'], support:['talk','coaching','academic','support','navigator'], speed:'week', tags:['Faculty & staff','Confidential','No cost'] },
  { id:'ocwr', name:'Michigan Medicine Office of Counseling and Workplace Resilience', short:'Counseling and Workplace Resilience', description:'Confidential short-term counseling, coaching and resilience support for Michigan Medicine faculty, staff and related groups.', action:'Explore Michigan Medicine support', url:'https://hr.umich.edu/benefits-wellness/health-well-being/mental-emotional-health/mental-health-counseling-consultation-services/michigan-medicine-office-counseling-workplace-resilience', audience:['medicine'], dimensions:['mental','occupational','social'], needs:['stress','balance','connection','unsure'], support:['talk','coaching','academic','support','navigator'], speed:'week', tags:['Michigan Medicine','Confidential','No cost'] },
  { id:'mhealthy', name:'MHealthy', short:'MHealthy', description:'Programs and services that support faculty and staff across physical, mental, financial and workplace well-being.', action:'Explore MHealthy', url:'https://hr.umich.edu/benefits-wellness/health-well-being/mhealthy', audience:['employee','medicine'], dimensions:['physical','mental','financial','occupational'], needs:['stress','active','sleep','balance','unsure'], support:['self','gym','class','habit','coaching','practical','check'], speed:'now', tags:['Faculty & staff','Programs & tools','Some destinations require login'] },
  { id:'coaching', name:'Wolverine Wellness Coaching', short:'Wellness Coaching', description:'A confidential one-on-one conversation for students to clarify goals, work through barriers and identify practical next steps.', action:'Explore wellness coaching', url:'https://wolverinewellness.umich.edu/wellness-coaching', audience:['student'], dimensions:['mental','physical','occupational','social'], needs:['stress','balance','sleep','connection','unsure'], support:['talk','coaching','navigator'], speed:'week', tags:['Students','One-on-one','Goal-focused'] },
  { id:'zones', name:'Student Life Wellness Zones', short:'Wellness Zones', description:'Drop-in spaces and tools for students to slow down, manage stress, rest and reset during the day.', action:'Find a Wellness Zone', url:'https://wolverinewellness.umich.edu/resources', audience:['student'], dimensions:['mental','physical','environmental'], needs:['stress','sleep','balance','unsure'], support:['self','quiet','reset'], speed:'now', tags:['Students','Drop-in','Self-guided'] },
  { id:'wsn', name:'Wolverine Support Network', short:'Wolverine Support Network', description:'Peer-facilitated groups where students can build community and talk openly about college life.', action:'Explore peer groups', url:'https://www.umichwsn.org/', audience:['student'], dimensions:['mental','social'], needs:['stress','connection','unsure'], support:['group','peer'], speed:'ongoing', tags:['Students','Peer support','Community'] },
  { id:'hadley', name:'Hadley Family Recreation & Well-Being Center', short:'Hadley Center', description:'A campus recreation and well-being facility for movement, exercise and community.', action:'Explore Hadley', url:'https://recreation.umich.edu/facility/hadley-family-recreation-well-being-center/', audience:['both'], dimensions:['physical','social'], needs:['active','sleep','balance','unsure'], support:['gym','class'], speed:'now', tags:['Campus facility','Movement','Check access details'] },
  { id:'recreation', name:'Michigan Recreation', short:'Michigan Recreation', description:'Group classes, intramural and club sports, personal training, outdoor trips and other ways to move with the U-M community.', action:'Browse activities', url:'https://recreation.umich.edu/', audience:['both'], dimensions:['physical','social','environmental'], needs:['active','connection','unsure'], support:['gym','class','outdoors','peer'], speed:'ongoing', tags:['Activities','Social','Check access details'] },
  { id:'sleep', name:'Wolverine Wellness Sleep Resources', short:'Sleep Resources', description:'Student-focused education and practical tools for sleep habits, rest and day-to-day energy.', action:'Explore sleep resources', url:'https://wolverinewellness.umich.edu/resources', audience:['student'], dimensions:['physical','mental'], needs:['sleep','stress','balance'], support:['habit','self'], speed:'now', tags:['Students','Self-guided','Sleep habits'] },
  { id:'uhc', name:'University Health & Counseling', short:'University Health & Counseling', description:'Medical, counseling and well-being services for U-M students when a concern is ongoing or needs professional attention.', action:'Explore health services', url:'https://uhc.umich.edu/', audience:['student'], dimensions:['physical','mental'], needs:['sleep','stress','unsure'], support:['health','talk','check'], speed:'week', tags:['Students','Medical care','Professional support'] },
  { id:'spectrum', name:'Spectrum Center', short:'Spectrum Center', description:'Education, advocacy, community and affirming support for LGBTQIA2S+ people across the U-M community.', action:'Visit Spectrum Center', url:'https://spectrumcenter.umich.edu/', audience:['both'], dimensions:['social','mental'], needs:['connection','stress','unsure'], support:['identity','peer','support'], speed:'ongoing', tags:['Campus community','Identity-affirming','Community'] },
  { id:'dean', name:'Dean of Students Office', short:'Dean of Students', description:'A central place for students to navigate personal, academic, financial or campus concerns that affect their experience.', action:'Contact the Dean of Students', url:'https://deanofstudents.umich.edu/', audience:['student'], dimensions:['financial','occupational','mental','social'], needs:['balance','connection','stress','unsure'], support:['academic','practical','support','navigator'], speed:'week', tags:['Students','Navigation help','Practical concerns'] },
  { id:'nature', name:'Nature Rx', short:'Nature Rx', description:'A U-M resource for discovering nature spaces around Ann Arbor and using time outdoors to pause and reset.', action:'Explore Nature Rx', url:'https://mbgna.umich.edu/nature-rx', audience:['both'], dimensions:['environmental','physical','mental'], needs:['active','stress','sleep','unsure'], support:['outdoors','self','reset'], speed:'now', tags:['Campus community','Nature','Self-guided'] },
  { id:'spiritual', name:'Religious and Spiritual Resources', short:'Religious and Spiritual Resources', description:'Reflection rooms, community partners, accommodations and other resources for religious and spiritual life at U-M.', action:'Browse spiritual resources', url:'https://studentlife.umich.edu/explore/community-belonging/rssl/resources/', audience:['both'], dimensions:['spiritual','social','mental'], needs:['connection','stress','unsure'], support:['identity','peer','quiet','check'], speed:'ongoing', tags:['Campus community','Reflection spaces','Community'] },
  { id:'financial', name:'Dean of Students Financial Concerns Support', short:'Financial Concerns Support', description:'Support for enrolled Ann Arbor students facing unexpected financial hardship and help identifying next steps.', action:'Explore financial support', url:'https://deanofstudents.umich.edu/student-support/critical-incident-response/financial-concerns/', audience:['student'], dimensions:['financial'], needs:['balance','unsure'], support:['practical','support'], speed:'week', tags:['Students','Financial support','Practical help'] },
  { id:'toolkit', name:'U-M Well-Being Toolkit', short:'Well-Being Toolkit', description:'Self-guided U-M materials organized across the eight dimensions of well-being.', action:'Browse the toolkit', url:'https://wellbeing.umich.edu/tools-resources/the-well-being-toolkit/', audience:['both'], dimensions:Object.keys(dimensionLabels), needs:['stress','active','sleep','connection','balance','unsure'], support:['self','habit','check','reset'], speed:'now', tags:['Campus community','Eight dimensions','Self-guided'] }
];

const paceFit = { now:{now:1,week:.3,ongoing:0}, week:{now:.7,week:1,ongoing:.3}, exploring:{now:.5,week:.7,ongoing:1} };
const resourceFilters = [{id:'all',label:'All resources'}, ...Object.entries(dimensionLabels).map(([id,label])=>({id,label})), {id:'urgent',label:'Urgent support'}];
const detailMatches = {
  'financial:housing':['financial','dean'], 'financial:daily':['financial','dean','mhealthy'], 'financial:planning':['mhealthy','toolkit'],
  'physical:sleep':['sleep','uhc','mhealthy'], 'physical:food':['uhc','mhealthy'], 'physical:movement':['hadley','recreation','mhealthy'], 'physical:medical':['uhc'], 'physical:substances':['uhc'], 'physical:sexual':['uhc'],
  'environmental:living':['dean','zones'], 'environmental:campus':['nature','zones','hadley'], 'environmental:climate':['nature','toolkit'],
  'mental:stress':['coaching','caps','fascco','ocwr','zones'], 'mental:mood':['caps','fascco','ocwr'], 'mental:recent':['caps','fascco','ocwr','coaching'], 'mental:describe':['toolkit','coaching','fascco','ocwr'],
  'social:community':['wsn','spectrum','recreation','spiritual'], 'social:support':['caps','fascco','ocwr','wsn'], 'social:belonging':['wsn','spectrum','spiritual'],
  'occupational:workload':['coaching','dean','fascco','ocwr','mhealthy'], 'occupational:direction':['coaching','dean','toolkit'], 'occupational:workplace':['fascco','ocwr','mhealthy'],
  'intellectual:learning':['coaching','toolkit','dean'], 'intellectual:creativity':['toolkit'], 'intellectual:direction':['coaching','dean','toolkit'],
  'spiritual:purpose':['spiritual','toolkit'], 'spiritual:values':['spiritual'], 'spiritual:community':['spiritual','spectrum']
};
const supportMatches = { talk:['talk','coaching','health'], self:['self','habit','reset','quiet'], connect:['group','peer','identity','class'], practical:['practical','support','academic','navigator'], notsure:['check','navigator'] };
let state = { screen:'welcome', role:null, q1Text:'', crisisShown:false, dimensions:[], primary:null, detail:null, supports:[], timing:null, resourceFilter:'all' };

function normalizeSafetyText(value){
  const spaced=String(value||'').toLowerCase().normalize('NFKD').replace(/[\u0300-\u036f]/g,'').replace(/[$013]/g,char=>({ '$':'s','0':'o','1':'i','3':'e' }[char])).replace(/[^a-z0-9]+/g,' ').replace(/([a-z])\1{2,}/g,'$1$1').trim().replace(/\s+/g,' ');
  return {spaced,compact:spaced.replace(/\s+/g,'')};
}
function mentionsSafetyConcern(value){
  const {spaced,compact}=normalizeSafetyText(value);
  if(!spaced)return false;
  const phrases=[/\b(kill|hurt|end)\s+(myself|my life)\b/,/\bwant(?:ed)?\s+to\s+die\b/,/\bunalive\s+myself\b/,/\b(?:suicide|suicidal|self harm|cut myself|overdose|kms)\b/,/\bno reason to live\b/,/\bbetter off without me\b/,/\b(?:can t|cannot) go on\b/,/\b(kill|hurt)\s+(him|her|them|someone|people)\b/,/\bnot safe at home\b/,/\b(?:assaulted|raped)\b/];
  return phrases.some(pattern=>pattern.test(spaced))||['killmyself','endmylife','wanttodie','unalivemyself','selfharm','cutmyself','suicide','suicidal','sucide','suicde','suiside','kms'].some(term=>compact.includes(term));
}

function roleGroup(role=state.role){ if(['undergrad','graduate'].includes(role))return'student'; if(['faculty','staff'].includes(role))return'employee'; if(role==='medicine')return'medicine'; return'all'; }
function isEligible(resource){ const group=roleGroup(); return group==='all'||resource.audience.includes('both')||resource.audience.includes(group); }
function scoreResource(resource){
  const detailIds=detailMatches[`${state.primary}:${state.detail}`]||[];
  const detailScore=detailIds.includes(resource.id)?6:(state.detail==='other'&&resource.dimensions.includes(state.primary)?3:0);
  const desiredSupports=state.supports.flatMap(id=>supportMatches[id]||[]);
  const supportScore=resource.support.some(tag=>desiredSupports.includes(tag))?2:0;
  return detailScore+supportScore+(paceFit[state.timing]?.[resource.speed]??0);
}
function rankedResources(){ return resources.filter(isEligible).map(resource=>({resource,score:scoreResource(resource)})).sort((a,b)=>b.score-a.score||a.resource.name.localeCompare(b.resource.name)); }

function render(){
  if(state.screen==='welcome')renderWelcome();
  if(state.screen==='role')renderAudience();
  if(state.screen==='checkin')renderCheckIn();
  if(state.screen==='crisis')renderSafetyScreen();
  if(state.screen==='dimensions')renderDimensions();
  if(state.screen==='detail')renderDetail();
  if(state.screen==='support')renderSupports();
  if(state.screen==='timing')renderQuestion(5,5,'How soon would you like to get started?','Choose the timing that feels right for you.',timingOptions,selectTiming);
  if(state.screen==='result')renderResult();
  if(state.screen==='resources')renderResources();
  window.scrollTo({top:0,behavior:'smooth'});requestAnimationFrame(()=>app.querySelector('h1')?.focus?.({preventScroll:true}));
}

function progress(step,total=5){return `<div class="progress-wrap" aria-label="Question ${step} of ${total}"><div class="progress-meta"><span>Question ${step} of ${total}</span><span>${Math.round(step/total*100)}%</span></div><div class="progress-track"><div class="progress-fill" style="width:${step/total*100}%"></div></div></div>`;}
function renderWelcome(){app.innerHTML=`<section class="shell welcome-shell"><div class="welcome-card"><div class="welcome-copy"><p class="eyebrow"><span class="eyebrow-dot"></span> One front door to existing U-M resources</p><h1 tabindex="-1">Find a place to <span class="highlight">start.</span></h1><p class="lead">Answer five plain questions to explore Ann Arbor well-being resources for students and employees. Results are suggestions, and the full directory is always available.</p><button class="primary-button" type="button" data-action="start">Start the questionnaire <svg aria-hidden="true" viewBox="0 0 24 24"><path d="M5 12h14m-6-6 6 6-6 6"/></svg></button><button class="secondary-button" type="button" data-action="browse-resources">Browse all resources</button><div class="privacy-note"><strong>Your answers stay private</strong><span>No login is required. Answers stay in this browser while you use the guide and are not saved or connected to your U-M account.</span></div><div class="trust-row" aria-label="Privacy information"><span class="trust-item"><svg viewBox="0 0 24 24"><path d="m5 12 4 4L19 6"/></svg> Nothing is saved</span><span class="trust-item"><svg viewBox="0 0 24 24"><rect x="4" y="10" width="16" height="11" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/></svg> No login required</span></div></div><aside class="welcome-aside" aria-label="What to expect"><p class="aside-label">What to expect</p><div class="steps-preview"><div class="preview-step"><span class="preview-number">1</span><div><strong>Choose your audience</strong><p>This only filters which resources are available to you.</p></div></div><div class="preview-step"><span class="preview-number">2</span><div><strong>Answer five questions</strong><p>Q1 is optional. The remaining questions use fixed choices.</p></div></div><div class="preview-step"><span class="preview-number">3</span><div><strong>Compare up to three options</strong><p>Or open the full directory at any time.</p></div></div></div></aside></div></section>`;}

function renderAudience(){renderQuestion(0,5,'Who are you?','This filters by audience only and is not saved.',roles,selectRole);const meta=app.querySelector('.progress-meta');if(meta)meta.innerHTML='<span>Audience screener</span><span>Before Q1</span>';const fill=app.querySelector('.progress-fill');if(fill)fill.style.width='0%';}

function renderCheckIn(){app.innerHTML=`<section class="shell">${progress(1)}<div class="question-card"><span class="privacy-label">Optional · not scored or saved</span><h1 tabindex="-1">How are you today?</h1><p class="question-subtitle">If you want, share one or two sentences. This answer does not affect your recommendations.</p><label class="text-label" for="q1-text">Your answer <span>(optional)</span></label><textarea id="q1-text" maxlength="400" rows="5" placeholder="You can leave this blank.">${state.q1Text}</textarea><p class="safety-note">This box isn’t read or answered by anyone. If you need help now, call or text 988.</p><div class="question-actions action-row"><button class="back-button" type="button" data-action="back">← Back</button><div><button class="secondary-button" type="button" data-action="skip-checkin">Skip</button><button class="primary-button" type="button" data-action="continue-checkin">Continue →</button></div></div></div></section>`;app.querySelector('#q1-text')?.addEventListener('input',event=>{state.q1Text=event.target.value;});}

function renderSafetyScreen(){app.innerHTML=`<section class="shell"><div class="question-card safety-screen"><span class="privacy-label">Help is available now</span><h1 tabindex="-1">You can get support without finishing this guide.</h1><p class="question-subtitle">We show this fixed information whenever an answer mentions certain safety-related words. No one reads your answer, and nothing was sent or saved.</p><div class="safety-links"><a href="tel:911"><strong>Immediate danger</strong><span>Call 911</span></a><a href="tel:988"><strong>988 Suicide &amp; Crisis Lifeline</strong><span>Call or text 988</span></a><a href="tel:+17347648312"><strong>CAPS urgent support</strong><span>734-764-8312 · Press 0 after hours</span></a></div><p class="safety-note">This screen does not diagnose you and does not change your results.</p><div class="question-actions action-row"><button class="back-button" type="button" data-action="back">← Edit my answer</button><button class="primary-button" type="button" data-action="continue-after-safety">Continue the questionnaire →</button></div></div></section>`;}

function renderQuestion(step,total,title,subtitle,options,handler){const cards=options.map(option=>`<button class="option-card" type="button" data-option="${option.id}"><span class="option-icon" aria-hidden="true">${icons[option.icon]}</span><span><strong>${option.title}</strong><small>${option.subtitle}</small></span><span class="option-arrow" aria-hidden="true">›</span></button>`).join('');app.innerHTML=`<section class="shell">${progress(step,total)}<div class="question-card"><span class="privacy-label">Private · your answer is not saved</span><h1 tabindex="-1">${title}</h1><p class="question-subtitle">${subtitle}</p><div class="option-grid">${cards}</div><div class="question-actions"><button class="back-button" type="button" data-action="back">← Back</button></div></div></section>`;app.querySelectorAll('[data-option]').forEach(button=>button.addEventListener('click',()=>handler(button.dataset.option)));}

function renderDimensions(){
  const cards=dimensions.map(option=>`<button class="option-card selectable ${state.dimensions.includes(option.id)?'is-selected':''}" type="button" data-dimension="${option.id}" aria-pressed="${state.dimensions.includes(option.id)}"><span class="option-icon" aria-hidden="true">${icons[option.icon]}</span><span><strong>${option.title}</strong><small>${option.subtitle}</small></span><span class="select-mark" aria-hidden="true">${state.dimensions.includes(option.id)?'✓':'+'}</span></button>`).join('');
  const primary=state.dimensions.length?`<fieldset class="primary-focus"><legend>Which one is your biggest focus?</legend><div>${state.dimensions.map(id=>`<button type="button" data-primary="${id}" aria-pressed="${state.primary===id}">${dimensionLabels[id]}${state.primary===id?' · Main focus':''}</button>`).join('')}</div></fieldset>`:'';
  app.innerHTML=`<section class="shell">${progress(2)}<div class="question-card"><span class="privacy-label">Private · your answer is not saved</span><h1 tabindex="-1">What’s taking up the most room right now?</h1><p class="question-subtitle">Choose up to three. Then mark one as your biggest focus.</p><div class="option-grid">${cards}</div>${primary}<div class="question-actions action-row"><button class="back-button" type="button" data-action="back">← Back</button><button class="primary-button" type="button" data-action="continue-dimensions" ${state.primary?'':'disabled'}>Continue →</button></div></div></section>`;
}

function renderDetail(){
  const data=followUps[state.primary];
  const opts=[...data.options.map(([id,title])=>({id,title,subtitle:'',icon:'compass'})),{id:'other',title:'Something else',subtitle:'Continue with broader options',icon:'compass'}];
  renderQuestion(3,5,data.title,`You chose ${dimensionLabels[state.primary]} as your biggest focus. Choose the closest option.`,opts,value=>{state.detail=value;state.screen='support';render();});
}

function renderSupports(){
  const cards=supportOptions.map(option=>`<button class="option-card selectable ${state.supports.includes(option.id)?'is-selected':''}" type="button" data-support="${option.id}" aria-pressed="${state.supports.includes(option.id)}"><span class="option-icon" aria-hidden="true">${icons[option.icon]}</span><span><strong>${option.title}</strong><small>${option.subtitle}</small></span><span class="select-mark" aria-hidden="true">${state.supports.includes(option.id)?'✓':'+'}</span></button>`).join('');
  app.innerHTML=`<section class="shell">${progress(4)}<div class="question-card"><span class="privacy-label">Private · your answer is not saved</span><h1 tabindex="-1">What kind of support sounds good?</h1><p class="question-subtitle">Choose one or more. There is no wrong answer.</p><div class="option-grid">${cards}</div><div class="question-actions action-row"><button class="back-button" type="button" data-action="back">← Back</button><button class="primary-button" type="button" data-action="continue-support" ${state.supports.length?'':'disabled'}>Continue →</button></div></div></section>`;
}

function selectRole(value){state.role=value;state.screen='checkin';render();}
function selectTiming(value){state.timing=value;state.screen='result';render();}

function renderResult(){const matches=rankedResources().slice(0,3).map(item=>item.resource);const [first,...others]=matches;const altCards=others.map(resource=>`<a class="alternative-card" href="${resource.url}" target="_blank" rel="noreferrer"><span><strong>${resource.short}</strong><p>${resource.description}</p><span class="audience-line">${resource.tags.join(' · ')}</span></span><span class="external-arrow" aria-hidden="true">↗</span></a>`).join('');app.innerHTML=`<section class="shell result-shell"><div class="result-intro"><p class="eyebrow"><span class="eyebrow-dot"></span> Your options</p><h1 tabindex="-1">These options fit what you told us.</h1><p>Here’s how they differ. Every result is a suggestion, and you can browse every resource below.</p></div><article class="match-card"><div class="match-main"><span class="match-label">Option 1 of ${matches.length}</span><h2>${first.name}</h2><p class="match-description">${first.description}</p><div class="match-meta">${first.tags.map(tag=>`<span class="meta-pill">${tag}</span>`).join('')}</div><a class="primary-button match-button" href="${first.url}" target="_blank" rel="noreferrer">${first.action}<svg aria-hidden="true" viewBox="0 0 24 24"><path d="M5 12h14m-6-6 6 6-6 6"/></svg></a></div></article>${others.length?`<section class="alternatives"><div class="section-title"><h2>${others.length===1?'Another close option':'Two more close options'}</h2><span>Up to three results total</span></div><div class="alternative-grid">${altCards}</div></section>`:''}<div class="result-privacy"><strong>Your answers remain private.</strong> Nothing you entered or selected was saved or connected to your U-M account. This guide is not a substitute for professional care.</div><div class="result-footer"><div><button class="restart-button" type="button" data-action="restart">↻ Start over</button><button class="restart-button" type="button" data-action="change-role">Change audience</button></div><button class="secondary-button" type="button" data-action="browse-resources">Browse all resources</button></div></section>`;}

function renderResources(){const visible=resources.filter(resource=>state.resourceFilter==='all'||(state.resourceFilter==='urgent'?false:resource.dimensions.includes(state.resourceFilter)));const filterButtons=resourceFilters.map(filter=>`<button class="filter-chip" type="button" data-filter="${filter.id}" aria-pressed="${state.resourceFilter===filter.id}">${filter.label}</button>`).join('');const urgentCard=state.resourceFilter==='all'||state.resourceFilter==='urgent'?`<article class="directory-card is-urgent"><div><span class="directory-badge">Urgent support</span><h2>Immediate help</h2><p>Call 911 for immediate danger, call or text 988 for crisis support, or use the U-M urgent resources shown here.</p><div class="directory-tags"><span>Always available</span><span>No need to finish the questions</span></div></div><button class="directory-action" type="button" data-action="open-urgent">View urgent options <span aria-hidden="true">→</span></button></article>`:'';const cards=visible.map(item=>`<article class="directory-card"><div><h2>${item.name}</h2><p>${item.description}</p><div class="directory-tags">${item.dimensions.map(d=>`<span>${dimensionLabels[d]}</span>`).join('')}</div><p class="directory-audience">${item.tags.join(' · ')}</p></div><a href="${item.url}" target="_blank" rel="noreferrer">${item.action}<span aria-hidden="true">↗</span></a></article>`).join('');app.innerHTML=`<section class="shell directory-shell"><button class="back-button directory-back" type="button" data-action="home">← Back to home</button><div class="directory-header"><p class="eyebrow"><span class="eyebrow-dot"></span> Resource directory</p><h1 tabindex="-1">Browse by U-M’s eight dimensions.</h1><p>Open each resource’s official page for current details, eligibility and sign-in requirements.</p></div><div class="filter-row" aria-label="Filter resources">${filterButtons}</div><p class="resource-count">Showing ${visible.length+(urgentCard?1:0)} entries</p><div class="directory-grid">${urgentCard}${cards}</div></section>`;}

function goBack(){if(state.screen==='role')state.screen='welcome';else if(state.screen==='checkin')state.screen='role';else if(state.screen==='crisis')state.screen='checkin';else if(state.screen==='dimensions')state.screen='checkin';else if(state.screen==='detail')state.screen='dimensions';else if(state.screen==='support')state.screen='detail';else if(state.screen==='timing')state.screen='support';render();}
function reset(next='welcome'){state={screen:next,role:null,q1Text:'',crisisShown:false,dimensions:[],primary:null,detail:null,supports:[],timing:null,resourceFilter:'all'};render();}
document.addEventListener('click',event=>{
  const action=event.target.closest('[data-action]')?.dataset.action;
  if(action==='start'){state.screen='role';render();}
  if(action==='browse-resources'){state.screen='resources';state.resourceFilter='all';render();}
  if(action==='back')goBack();
  if(action==='skip-checkin'){state.q1Text='';state.screen='dimensions';render();}
  if(action==='continue-checkin'){state.crisisShown=mentionsSafetyConcern(state.q1Text);state.screen=state.crisisShown?'crisis':'dimensions';render();}
  if(action==='continue-after-safety'){state.screen='dimensions';render();}
  if(action==='continue-dimensions'&&state.primary){state.screen='detail';render();}
  if(action==='continue-support'&&state.supports.length){state.screen='timing';render();}
  if(action==='restart')reset('role');
  if(action==='change-role'){state.role=null;state.screen='role';render();}
  if(action==='home'){event.preventDefault();reset('welcome');}
  if(action==='open-urgent')urgentDialog.showModal();
  if(action==='close-urgent')urgentDialog.close();
  const dimension=event.target.closest('[data-dimension]')?.dataset.dimension;
  if(dimension){const chosen=state.dimensions.includes(dimension);if(chosen){state.dimensions=state.dimensions.filter(id=>id!==dimension);if(state.primary===dimension)state.primary=state.dimensions[0]||null;}else if(state.dimensions.length<3){state.dimensions.push(dimension);state.primary=state.primary||dimension;}render();}
  const primary=event.target.closest('[data-primary]')?.dataset.primary;if(primary){state.primary=primary;render();}
  const support=event.target.closest('[data-support]')?.dataset.support;if(support){state.supports=state.supports.includes(support)?state.supports.filter(id=>id!==support):[...state.supports,support];render();}
  const filter=event.target.closest('[data-filter]');if(filter){state.resourceFilter=filter.dataset.filter;render();}
});
urgentDialog.addEventListener('click',event=>{if(event.target===urgentDialog)urgentDialog.close();});
render();

