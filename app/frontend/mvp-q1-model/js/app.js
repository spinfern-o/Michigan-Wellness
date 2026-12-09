/* Well-being Resource Finder: reviewed rule matching, rendering, and transitions.
   Content lives in content.js. Nothing typed or chosen is stored or sent anywhere. */
(function(){
"use strict";

/* ---------- STATE (memory only) ---------- */
const STEPS = ["landing","role","q1","q2","q3","q4","q5","results"];
const QSTEPS = ["role","q1","q2","q3","q4","q5"];
/* model: the on-device Q1 result {emotions, crisisScore}, or null. Memory only: never logged, stored, sent or put in the DOM. */
const S0 = ()=>({step:"landing", role:null, q1:"", crisis:false, dims:[], q3:null, q4:[], q5:null, model:null});
let st = S0();
let reviewer = false;
let busy = false;
let autoTimer = null;

const $ = s=>document.querySelector(s);
const stage = $("#stage"), fx = $("#fx");
const esc = s=>String(s).replace(/[&<>"']/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c]));
const role = ()=>ROLES.find(r=>r.id===st.role);
const reduced = ()=>matchMedia("(prefers-reduced-motion: reduce)").matches;
const wait = ms=>new Promise(r=>setTimeout(r,ms));

/* ---------- QUESTION ROUTING ---------- */
function q3Options(){
  const d = st.dims[0]; if(!d) return [];
  const bank = Q3[d]; const w = role()?.wording||"student";
  let opts;
  if(w==="employee") opts = bank.employee||bank.student;
  else if(w==="both"){ opts=[...bank.student]; (bank.employee||[]).forEach(e=>{ if(!opts.some(x=>x.id===e.id)) opts.push(e)}); }
  else opts = bank.student;
  const list = opts.map(x=>({id:x.id,label:x.label,tags:[x.id],dims:[d],kind:"core"}));
  const seenFam = new Set();
  st.dims.slice(1).forEach(side=>{
    const direct = d+"|"+side, reverse = side+"|"+d;
    const key = BRIDGES[direct] ? direct : BRIDGES[reverse] ? reverse : direct;
    const fam = DIMS[side].family;
    if(BRIDGES[key]) { list.push({id:"bridge_"+key,label:BRIDGES[key].label,tags:BRIDGES[key].tags,dims:[d,side],kind:"bridge"}); seenFam.add(fam); }
    else if(!seenFam.has(fam)) { seenFam.add(fam); list.push({id:"tmpl_"+key,label:FAMILY_TEMPLATE[fam],tags:[],dims:[d,side],kind:"template"}); }
  });
  return list;
}
function eligible(){ const aud = role()?.aud||ROLES[6].aud; return RESOURCES.filter(r=>r.aud.some(a=>aud.includes(a))); }

/* ---------- REVIEWED HYBRID MATCHING ----------
   Q3 uses explicit answer-to-resource tables. Resource metadata never creates a
   recommendation by itself. Arjun's bridge behavior is retained, but its bonus is
   awarded only to resources explicitly approved for that bridge rule. */
function manualMatch(r){
  const q=st.q3, primary=st.dims[0];
  if(!q||!primary) return {base:0,bonus:0,kind:"none"};
  if(q==="else") return {base:(BROAD_RULES[primary]||[]).includes(r.id)?CFG.BROAD:0,bonus:0,kind:"broad"};
  if(q.kind==="core"){
    const ids=EXACT_RULES[`${primary}:${q.id}`]||[];
    return {base:ids.includes(r.id)?CFG.EXACT:0,bonus:0,kind:"exact"};
  }
  if(q.kind==="bridge"){
    const rule=BRIDGE_RULES[q.id]||{resources:[],bonus:[]};
    const base=rule.resources.includes(r.id)?CFG.EXACT:0;
    return {base,bonus:base&&rule.bonus.includes(r.id)?CFG.BRIDGE_BONUS:0,kind:"bridge"};
  }
  if(q.kind==="template"){
    const sets=q.dims.map(d=>BROAD_RULES[d]||[]), ids=new Set(sets.flat());
    const both=sets.length>1&&sets.every(list=>list.includes(r.id));
    return {base:ids.has(r.id)?CFG.BROAD:0,bonus:both?CFG.BRIDGE_BONUS:0,kind:"broad-bridge"};
  }
  return {base:0,bonus:0,kind:"none"};
}
function scoreOne(r){
  const match=manualMatch(r);
  const sel = st.q4.filter(x=>x!=="unsure");
  const q4 = sel.length===0 ? CFG.UNSURE : (sel.some(x=>r.support.includes(x)) ? CFG.SUPPORT : 0);
  const q5 = st.q5 ? PACE_FIT[st.q5][r.speed] : 0;
  const total = match.base+match.bonus+q4+q5;
  return {r,q3:match.base,bonus:match.bonus,q4,q5,total,emo:emoFit(r),matchKind:match.kind};
}
/* Tie-break only: min(1, sum of the Q1 model's scores over the resource's emotion tags). Neutral is ignored;
   untagged resources, and every resource when there is no model result, score 0, so the order is as before. */
function emoFit(r){
  const e=st.model&&st.model.emotions; if(!e||!r.emotions||!r.emotions.length) return 0;
  return Math.min(1, r.emotions.filter(x=>x!=="neutral").reduce((s,x)=>s+(Number(e[x])||0),0));
}
function ranked(){ return eligible().map(scoreOne).sort((a,b)=>b.total-a.total || b.emo-a.emo || a.r.name.localeCompare(b.r.name)); }
function topResults(all){
  const pool = all.filter(x=>x.q3>0); if(!pool.length) return [];
  const best = pool[0].total;
  return pool.filter(x=>best-x.total<=CFG.TIE_MARGIN).slice(0,CFG.CAP);
}
/* Q1 safety check. Crisis is add-only: keywords OR the on-device model (AGENT.md rule 1).
   If the model is missing, still loading after MODEL_WAIT_MS, or fails, this is exactly the keyword check. */
const MODEL_WAIT_MS = 3000;
async function q1Crisis(text){
  const keyword = crisisMatch(text);
  let clf=null, out=null;
  try{
    clf = await Promise.race([Promise.resolve(window.q1Model), wait(MODEL_WAIT_MS).then(()=>null)]);
    out = clf ? await clf.classify(text) : null;
  }catch(_){ out=null; }
  st.model = out;
  const modelHit = !!(out && clf && clf.meta && out.crisisScore >= clf.meta.crisisThreshold);
  return keyword || modelHit;
}
function crisisMatch(text){
  const t = " "+text.toLowerCase().replace(/[’`]/g,"'").replace(/[^a-z' -]/g," ").replace(/\s+/g," ")+" ";
  const t2 = t.replace(/'/g,"");
  return CRISIS_PHRASES.some(p=>t.includes(p)||t2.includes(p.replace(/'/g,"")));
}

/* ---------- COLOR HELPERS ---------- */
function inkFor(hex){
  const n=parseInt(hex.slice(1),16), c=[n>>16&255,n>>8&255,n&255].map(v=>{v/=255;return v<=.03928?v/12.92:((v+.055)/1.055)**2.4});
  return (.2126*c[0]+.7152*c[1]+.0722*c[2]) > .18 ? "#00274C" : "#FFFFFF";
}
function petalVars(d){
  const c = PETAL_COLOR[d];
  return `--petal:${c};--petal-ink:${inkFor(c)};--petal-soft:color-mix(in srgb, ${c} 14%, var(--surface))`;
}

/* ---------- FLOWER (Model of Well-being mark) ----------
   Each petal is a square with one corner at the center and the opposite corner pointing out;
   the two side corners are fully rounded. Petal i is rotated i*45deg clockwise from the top.
   Each petal sits over the one before it (clockwise), and the last one also sits under the first,
   so the last petal is drawn twice: once first, and once on top clipped to the half next to petal 6. */
const PH = 50, PR = PH/Math.SQRT2;
const PETAL_D = `M0 0L${-PH/2} ${-PH/2}A${PR.toFixed(3)} ${PR.toFixed(3)} 0 0 1 ${-PH/2} ${-1.5*PH}L0 ${-2*PH}L${PH/2} ${-1.5*PH}A${PR.toFixed(3)} ${PR.toFixed(3)} 0 0 1 ${PH/2} ${-PH/2}Z`;
const ang = i => i*Math.PI/4 - Math.PI/2;
const pt = (i,d)=>[Math.cos(ang(i))*d, Math.sin(ang(i))*d];
const f2 = n=>n.toFixed(2);
let clipN = 0;

function petalG(d,i,op,extra=""){
  const [bx,by]=pt(i,PH);
  return `<g class="pg" data-pg="${d}"${extra}><path class="petal" data-petal="${d}" d="${PETAL_D}" transform="rotate(${i*45})" fill="${PETAL_COLOR[d]}" fill-opacity="${op}"/><circle class="pbody" data-body="${d}" cx="${f2(bx)}" cy="${f2(by)}" r="${f2(PR)}" fill="none"/></g>`;
}
function flowerLayers(opFor){
  const id = "wbclip"+(++clipN), last = DIM_ORDER.length-1, dl = DIM_ORDER[last];
  /* the last petal goes under everything, then its overlap with petal 6 is drawn again on top
     (clipped to petal 6's shape), so it sits over petal 6 and under petal 0 like the real mark */
  return `<clipPath id="${id}"><path d="${PETAL_D}" transform="rotate(${(last-1)*45})"/></clipPath>`
    + [last,0,1,2,3,4,5,6].map(i=>petalG(DIM_ORDER[i],i,opFor(DIM_ORDER[i]))).join("")
    + petalG(dl,last,opFor(dl),` clip-path="url(#${id})"`);
}
/* Non-interactive flower: hero, header mark, results. Chosen petals stay strong, others fade. */
function flowerArt(selected){
  const any = selected.length>0;
  return flowerLayers(d=> !any ? .93 : selected.includes(d) ? .95 : .16);
}

/* The clickable flower for the "choose up to 3" question. */
function flowerPicker(){
  let badges="", hits="";
  DIM_ORDER.forEach((d,i)=>{
    const [lx,ly]=pt(i,112);
    const a0=ang(i)-Math.PI/8, a1=ang(i)+Math.PI/8, R=150;
    const wedge=`M0 0L${f2(Math.cos(a0)*R)} ${f2(Math.sin(a0)*R)}A${R} ${R} 0 0 1 ${f2(Math.cos(a1)*R)} ${f2(Math.sin(a1)*R)}Z`;
    const cx=Math.cos(ang(i)), cy=Math.sin(ang(i));
    const anchor = cx>.3?"start":cx<-.3?"end":"middle";
    const base = cy<-.5?"auto":cy>.5?"hanging":"central";
    badges+=`<g class="badge" data-badge="${d}" style="opacity:0"><rect x="-10" y="-10" width="20" height="20" fill="#0F2449"/><text fill="#FFFFFF"></text></g>`;
    hits+=`<g class="hit" role="button" tabindex="0" data-dim="${d}" aria-pressed="false" aria-label="${DIMS[d].label}: ${esc(DIMS[d].tile)}">
      <path d="${wedge}"/><text class="lbl" data-lbl="${d}" x="${f2(lx)}" y="${f2(ly)}" text-anchor="${anchor}" dominant-baseline="${base}">${DIMS[d].label}</text></g>`;
  });
  return `<svg class="flower" id="picker" viewBox="-222 -134 444 268" role="group" aria-label="Model of Well-being flower with eight petals">
    <g class="petals">${flowerLayers(()=>.93)}</g>
    <g class="outlines">${DIM_ORDER.map((d,i)=>`<g data-og="${d}"><path class="ol" data-ol="${d}" d="${PETAL_D}" transform="rotate(${i*45})"/></g>`).join("")}</g>${badges}
    <g class="core"><circle r="15"/><text id="coreN" y="1" dominant-baseline="central">0</text></g>
    ${hits}</svg>`;
}

function updatePicker(){
  const svg = $("#picker"); if(!svg) return;
  const any = st.dims.length>0, full = st.dims.length>=3;
  DIM_ORDER.forEach((d,i)=>{
    const k = st.dims.indexOf(d), on = k>=0;
    const [ox,oy] = pt(i, on?7:0);
    svg.querySelectorAll(`[data-petal="${d}"]`).forEach(c=>c.setAttribute("fill-opacity", on ? .95 : full ? .14 : any ? .26 : .93));
    svg.querySelectorAll(`[data-pg="${d}"],[data-og="${d}"]`).forEach(g=>g.style.transform = `translate(${f2(ox)}px,${f2(oy)}px)`);
    const b = svg.querySelector(`[data-badge="${d}"]`), [bx,by]=pt(i, on?78:70);
    b.style.transform = `translate(${f2(bx)}px,${f2(by)}px) scale(${on?1:.4})`; b.style.opacity = on?1:0;
    if(on) b.querySelector("text").textContent = k+1;
    svg.querySelector(`[data-lbl="${d}"]`).classList.toggle("on", on);
    const h = svg.querySelector(`.hit[data-dim="${d}"]`);
    h.setAttribute("aria-pressed", on);
    h.setAttribute("aria-label", `${DIMS[d].label}: ${DIMS[d].tile}${on?(k===0?". Selected, biggest focus":". Selected, also on my mind"):""}`);
  });
  $("#coreN").textContent = `${st.dims.length}/3`;
  $("#picks").innerHTML = picksList();
  const nx = stage.querySelector('[data-act="next"]'); if(nx) nx.disabled = !any;
  updateMark(); renderReview();
}
function picksList(){
  const rows = st.dims.map((d,k)=>`<li>
    ${petalIcon(d,22,"sw")}
    <span class="nm"><span class="tag">${k===0?"1 · Biggest focus":(k+1)+" · Also on my mind"}</span>${DIMS[d].label}</span>
    ${k>0?`<button type="button" class="mk" data-primary="${d}">Make biggest focus</button>`:""}
    <button type="button" class="x" data-dim="${d}" aria-label="Remove ${DIMS[d].label}"><svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M2 2l8 8M10 2l-8 8" stroke="currentColor" stroke-width="2"/></svg></button></li>`);
  if(st.dims.length===0) rows.push(`<li class="empty">Choose a petal to set your biggest focus.</li>`);
  else if(st.dims.length<3) rows.push(`<li class="empty">You can add ${3-st.dims.length===1?"one more":"up to two more"}.</li>`);
  return rows.join("");
}
function peek(d){
  const p = $("#peek"); if(!p) return;
  if(!d){ p.innerHTML = `<b>Eight dimensions of well-being</b><span>Hover over or select a petal to see what it covers.</span><span class="norm">Using campus support is a normal part of student life.</span>`; return; }
  p.innerHTML = `<b>${petalIcon(d,20)}${DIMS[d].label}</b><span>${esc(DIMS[d].tile)}</span><span class="norm">You are not the only person looking for support in this area.</span>`;
}
/* The single-petal icon from the U-M site: square top-right and bottom-left corners, rounded the other two. */
function petalIcon(d,size=16,cls="pi"){
  return `<svg class="${cls}" width="${size}" height="${size}" viewBox="0 0 20 20" aria-hidden="true"><path d="M20 0V10A10 10 0 0 1 10 20H0V10A10 10 0 0 1 10 0Z" fill="${PETAL_SOLID[d]}"/></svg>`;
}
function updateMark(){ $("#mark").innerHTML = flowerArt(st.dims); }

/* ---------- VIEWS ---------- */
const TICK = `<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5l3 3 7-7" fill="none" stroke="currentColor" stroke-width="2.4"/></svg>`;
function progress(){
  const i = QSTEPS.indexOf(st.step); if(i<0) return "";
  return `<div class="progress" role="img" aria-label="Question ${i+1} of ${QSTEPS.length}">${QSTEPS.map((_,k)=>`<i class="${k<=i?'on':''}"></i>`).join("")}</div>`;
}
function qhead(eyebrow, title, extra=""){
  const i = QSTEPS.indexOf(st.step);
  return `<div class="qhead" data-st>${extra}<p class="eyebrow">${i>=0?`Question ${i+1} of ${QSTEPS.length}`:""}${eyebrow?`<span>${eyebrow}</span>`:""}</p><h2>${title}</h2></div>${progress()}`;
}
function nav(canNext, nextLabel="Next", hideBack=false){
  return `<div class="nav" data-st>${hideBack?"<span></span>":`<button class="link" type="button" data-act="back">Back</button>`}
    <button class="btn primary" type="button" data-act="next" ${canNext?"":"disabled"}>${nextLabel}</button></div>`;
}
function choice(id,label,on,multi,sub,extra="",dots=""){
  return `<button type="button" class="choice ${multi?'multi':''} ${extra}" aria-pressed="${on}" data-pick="${esc(id)}" data-st>
    <span class="tick">${TICK}</span><span class="cl">${esc(label)}${sub?`<span class="sub">${esc(sub)}</span>`:""}</span>${dots}</button>`;
}
function crisisLines(){
  return `<div class="lines">${CRISIS.map(c=>`<div class="cline" data-st><span class="nm">${esc(c.name)}</span><b>${esc(c.how)}</b><span>${esc(c.note)}</span></div>`).join("")}</div>`;
}
function petalHead(d){
  const i = DIM_ORDER.indexOf(d);
  /* one petal drawn pointing up and to the right, like the top-right petal of the mark */
  return `<svg class="petalhead" id="petalhead" viewBox="0 -70.71 70.71 70.71" aria-hidden="true"><path d="${PETAL_D}" transform="rotate(45)" fill="#FFFDF6"/><path d="${PETAL_D}" transform="rotate(45)" fill="${PETAL_COLOR[d]}" fill-opacity=".93"/><circle id="petalbody" cx="35.36" cy="-35.36" r="${f2(PR)}" fill="none"/></svg>`;
}

function view(){
  const step = st.crisis ? "crisis" : st.step;
  if(step==="landing") return {cls:"landing", html:`
    <div class="hero">
      <div class="heroblock" data-st>
        <h1>Find support that fits what's on your mind.</h1>
        <p class="herolead">A private outreach guide that helps you discover existing campus resources and choose a starting point. It does not assess or label your mental health.</p>
        <button class="btn cta" type="button" data-act="next">Find the right resource for you</button>
        <button class="link hero-browse" type="button" data-act="browse">Browse all resources</button>
        <p class="herotime">About 2 minutes · Anonymous</p>
      </div>
      <button class="heroart" type="button" data-act="next" data-st aria-label="Start the quiz"><svg class="hero-flower" id="heroFlower" viewBox="-104 -104 208 208" aria-hidden="true">${flowerArt([])}</svg></button>
    </div>
    <h2 class="sect" data-st>Before you start</h2>
    <ul class="band points" data-st><li>No account, and nothing you answer is saved.</li><li>Resource navigation only—you choose what fits.</li><li>Not a clinical assessment or crisis service.</li></ul>`};
  if(step==="role") return {html:`${qhead("Before we start","Which describes you?")}
      <p class="lead" data-st>This only decides which resources you're eligible for. You can change it later.</p>
      <div class="choices band">${ROLES.map(r=>choice(r.id,r.label,st.role===r.id)).join("")}</div>${nav(!!st.role)}`};
  if(step==="q1") return {html:`${qhead("Optional",`<label for="q1">How are you today?</label>`)}
      <p class="lead" data-st>A sentence or two, if you'd like. You can skip this.</p>
      <div data-st><textarea id="q1" maxlength="400" placeholder="Type here, or skip">${esc(st.q1)}</textarea>
      <p class="boxnote">This anonymous guide helps connect you to resources. Your message is read by a small model that runs only on this device; it is never sent or saved and won't receive a direct response. If you need help now, call or text 988.</p></div>
      ${nav(true, st.q1.trim()?"Next":"Skip")}`};
  if(step==="crisis") return {cls:"care", html:`<div class="carehead"><h2>Support is available right now</h2></div>
      <p class="lead" data-st>If you're going through something hard, you don't have to wait for a quiz. These are free and confidential, and someone will answer.</p>
      ${crisisLines()}
      <div class="nav" data-st><span></span><button class="btn primary" type="button" data-act="continue">Continue the quiz</button></div>`};
  if(step==="q2") return {html:`${qhead("Choose up to 3","What's taking up the most room in your life right now?")}
      <p class="lead" data-st>It is common for several parts of well-being to overlap. Your first choice is your biggest focus; others are “also on my mind.”</p>
      <div class="flowerq"><div class="flowerwrap" data-st>${flowerPicker()}</div>
        <div class="picks" data-st><div class="peek" id="peek"></div><h3 class="mini">Your choices</h3><ol class="picklist" id="picks" aria-label="Your choices"></ol></div></div>
      ${nav(st.dims.length>0)}`, after:()=>{ updatePicker(); peek(st.dims[0]); }};
  if(step==="q3"){
    const d=st.dims[0], opts=q3Options();
    const dots = x=> x.kind==="core" ? "" : `<span class="dots" aria-hidden="true">${x.dims.map(dd=>petalIcon(dd,13)).join("")}</span>`;
    return {cls:"tinted", vars:petalVars(d), html:`${qhead(`<span class="dimchip" id="dimchip">${petalIcon(d,16)}${DIMS[d].label}</span>`, esc(Q3[d].stem), petalHead(d))}
      <p class="lead" data-st>Pick the one that fits best.</p>
      <div class="choices band">${opts.map(x=>choice(x.id,x.label,!!(st.q3&&st.q3.id===x.id),false,null,x.kind!=="core"?"bridge":"",dots(x))).join("")}
      ${choice("else","Something else",st.q3==="else",false,"We'll show options by area instead","else")}</div>${nav(!!st.q3)}`};
  }
  if(step==="q4") return {html:`${qhead("Choose any","What kind of support sounds good?")}<p class="lead" data-st>Pick as many as you like.</p>
      <div class="choices band">${SUPPORT.map(s=>choice(s.id,s.label,st.q4.includes(s.id),true,s.sub)).join("")}</div>${nav(st.q4.length>0)}`};
  if(step==="q5") return {html:`${qhead("Last question","How soon would you like to get started?")}<p class="lead" data-st>There's no wrong answer.</p>
      <div class="choices band one">${PACE.map(p=>choice(p.id,p.label,st.q5===p.id)).join("")}</div>${nav(!!st.q5,"See options")}`};
  if(step==="directory"){
    const roleSel = `<label class="inline-select" for="roleEdit" data-st>Showing resources for <select id="roleEdit">${ROLES.map(r=>`<option value="${r.id}" ${r.id===st.role?"selected":""}>${esc(r.label)}</option>`).join("")}</select></label>`;
    return {html:`${qhead("Resource directory","Browse all eight dimensions.")}<p class="lead" data-st>Every entry links to the owning unit's page. Labels summarize audience, support style, pace, and login requirements.</p>${roleSel}<div class="res-plain" data-st>${browseGroups(DIM_ORDER)}</div><p class="disclaim" data-st>Official pages remain the source of truth for current details and eligibility.</p><div class="nav" data-st><button class="btn line" type="button" data-act="home">Back to start</button><span></span></div>`};
  }
  if(step==="results") return {html:renderResults()};
}

function audienceLabel(r){
  const a=new Set(r.aud);
  if(a.has("student")&&a.has("campus_employee")&&a.has("med_employee")) return "U-M community";
  if(a.has("student")&&a.size===1) return "Students";
  if(a.has("med_employee")&&!a.has("campus_employee")) return "Michigan Medicine";
  if(a.has("campus_employee")||a.has("med_employee")) return "Faculty & staff";
  return "Check eligibility";
}
function quickChips(r, compact=false){
  const labels=[audienceLabel(r),SPEED_LABEL[r.speed],...r.support.slice(0,compact?1:2).map(s=>SUPPORT_LABEL[s])];
  if(r.login) labels.push("Needs U-M login");
  return labels.slice(0,compact?3:5).map(label=>`<span class="chip${label.includes("login")?" login":""}">${esc(label)}</span>`).join("");
}
function cardFor(x){
  const r=x.r, q=st.q3;
  const why = q==="else"
    ? `A broader ${DIMS[st.dims[0]].label.toLowerCase()} match from the reviewed mapping table.`
    : q&&q.kind==="bridge"
      ? `Reviewed for the combined concern “${esc(q.label)}”${x.bonus?" and covers both focus areas":""}.`
      : q&&q.kind==="template"
        ? `A reviewed broader match for the concerns you combined.`
        : `Reviewed for “${esc(q&&q.label?q.label:"your selected concern")}.`;
  const strip = (r.dims.filter(d=>st.dims.includes(d)).length?r.dims.filter(d=>st.dims.includes(d)):r.dims.slice(0,1));
  return `<article class="res" data-st><span class="strip" aria-hidden="true">${strip.map(d=>`<i style="background:${PETAL_SOLID[d]}"></i>`).join("")}</span>
    <h3>${esc(r.name)}</h3><div class="unit">${esc(r.unit)}</div><p>${esc(r.diff)}</p>
    <div class="chips">${quickChips(r)}</div>
    <div class="why">${why}</div>
    <div><a class="visit" href="${esc(r.url)}" target="_blank" rel="noopener">Visit their page</a>${r.linkPending?` <span class="small">(sample link)</span>`:""}</div></article>`;
}
function browseGroups(dims){
  const scored = eligible().map(scoreOne);
  return `<div class="groups">${dims.map(d=>{ const items = scored.filter(x=>x.r.dims.includes(d)).sort((a,b)=>(b.q4+b.q5)-(a.q4+a.q5)||a.r.name.localeCompare(b.r.name));
    return `<div class="group"><h4>${petalIcon(d,16)}${DIMS[d].label}</h4><ul>${items.map(x=>`<li><a href="${esc(x.r.url)}" target="_blank" rel="noopener">${esc(x.r.name)}</a><span class="resource-unit">${esc(x.r.unit)}</span><span class="mini-chips">${quickChips(x.r,true)}</span></li>`).join("")||'<li class="small">Nothing listed yet for this group.</li>'}</ul></div>`}).join("")}</div>`;
}
function renderResults(){
  const all = ranked(); const top = topResults(all);
  const roleSel = `<label class="inline-select" for="roleEdit" data-st>Showing resources for <select id="roleEdit">${ROLES.map(r=>`<option value="${r.id}" ${r.id===st.role?"selected":""}>${esc(r.label)}</option>`).join("")}</select></label>`;
  const head = (t,l)=>`<div class="qhead rhead" data-st><svg viewBox="-104 -104 208 208" aria-hidden="true">${flowerArt(st.dims)}</svg><p class="eyebrow">Your options</p><h2>${t}</h2></div><p class="lead" data-st>${l}</p>`;
  let body;
  if(top.length) body = `${head("These all fit what you told us.","Each option passed the reviewed Q3 mapping rule and is within one point of the strongest match. Pick whichever feels right, or none.")}${roleSel}<div class="results">${top.map(cardFor).join("")}</div>`;
  else body = `${head("Here are options by area.","No reviewed rule produced a strong specific match, so the directory remains available by dimension.")}${roleSel}<div class="res-plain" data-st>${browseGroups(st.dims.length?st.dims:DIM_ORDER)}</div>`;
  return `${body}
    <details class="browse" data-st><summary>Browse all eight dimensions</summary>${browseGroups(DIM_ORDER)}</details>
    <p class="disclaim" data-st>This is a resource-navigation and outreach tool, not a clinical assessment, mental health professional, monitored service, or crisis service. If you need help now, call or text 988, or use the “Need help now?” button at the top of any screen.</p>
    <div class="nav" data-st><button class="link" type="button" data-act="back">Back</button><button class="btn line" type="button" data-act="restart">Start over</button></div>`;
}

/* ---------- RENDER ---------- */
function paint(){
  const v = view();
  stage.innerHTML = `<section class="screen ${v.cls||""}" style="${v.vars||""}">${v.html}</section>`;
  if(v.after) v.after();
  const ta=$("#q1"); if(ta) ta.addEventListener("input",e=>{st.q1=e.target.value; const b=stage.querySelector('[data-act="next"]'); if(b) b.textContent=st.q1.trim()?"Next":"Skip";});
  const h = stage.querySelector("h1,h2"); if(h) h.tabIndex=-1;
  updateMark(); renderReview();
  document.body.classList.toggle("home", st.step==="landing" && !st.crisis);
  busy=false;   /* the new screen is usable while its entrance animation plays */
  const ae=document.activeElement; if(!ae||ae===document.body||!ae.isConnected) focusHead();
  return stage.firstElementChild;
}
function focusHead(){ const h=stage.querySelector("h1,h2"); if(h) h.focus({preventScroll:true}); }

/* ---------- TRANSITIONS ---------- */
const anim = (el,kf,o)=> el ? el.animate(kf,Object.assign({fill:"both",easing:"cubic-bezier(.22,.8,.24,1)"},o)).finished.catch(()=>{}) : Promise.resolve();
function staggerIn(scr, base=60, gap=45, dy=14){
  const items=[...scr.querySelectorAll("[data-st]")];
  return Promise.all(items.map((el,i)=>anim(el,[{opacity:0,transform:`translateY(${dy}px)`},{opacity:1,transform:"none"}],{duration:420,delay:base+i*gap}).then(()=>{ el.getAnimations().forEach(a=>a.cancel()); })));
}
function clearAnims(el){ if(el) el.getAnimations({subtree:true}).forEach(a=>a.cancel()); }
function scrollTop(){ window.scrollTo({top:0,behavior:"instant"}); }

async function slideOut(dir){
  const old=stage.firstElementChild; if(!old) return;
  await anim(old,[{opacity:1,transform:"none"},{opacity:0,transform:`translateX(${dir*-48}px) scale(.985)`}],{duration:220,easing:"cubic-bezier(.5,0,.75,0)"});
}
async function slideIn(dir){
  const scr=paint(); scrollTop();
  const a=anim(scr,[{opacity:0,transform:`translateX(${dir*48}px)`},{opacity:1,transform:"none"}],{duration:380});
  await Promise.all([a, staggerIn(scr)]); clearAnims(scr);
}
async function fadeSwap(ms=220){
  await anim(stage.firstElementChild,[{opacity:1},{opacity:0}],{duration:ms});
  const scr=paint(); scrollTop();
  await anim(scr,[{opacity:0},{opacity:1}],{duration:ms*1.6}); clearAnims(scr);
}

/* Petals open one by one when the flower question appears. */
function bloom(scr){
  const gs=[...scr.querySelectorAll("#picker .pg")];
  gs.forEach((g,i)=>anim(g,[{transform:"scale(0) rotate(-60deg)",opacity:0},{transform:"none",opacity:1}],{duration:700,delay:120+i*55,easing:"cubic-bezier(.34,1.4,.5,1)"}).then(()=>g.getAnimations().forEach(a=>a.cancel())));
  const lb=[...scr.querySelectorAll("#picker .lbl")];
  lb.forEach((t,i)=>anim(t,[{opacity:0},{opacity:1}],{duration:400,delay:380+i*55}).then(()=>t.getAnimations().forEach(a=>a.cancel())));
}

/* Landing to first question: the hero flower flies into the header mark. */
async function flyToMark(){
  const hero=$("#heroFlower"), mark=$("#mark"), old=stage.firstElementChild;
  const a=hero.getBoundingClientRect(), b=mark.getBoundingClientRect();
  const clone=hero.cloneNode(true); clone.removeAttribute("id");
  Object.assign(clone.style,{left:a.left+"px",top:a.top+"px",width:a.width+"px",height:a.height+"px",transformOrigin:"50% 50%"});
  fx.appendChild(clone); hero.style.visibility="hidden";
  document.body.classList.add("flying");   /* keep the block M showing until the flower lands on it */
  const s=b.width/a.width;
  const dx=(b.left+b.width/2)-(a.left+a.width/2), dy=(b.top+b.height/2)-(a.top+a.height/2);
  const fly=anim(clone,[{transform:"none"},{transform:`translate(${dx}px,${dy}px) scale(${s}) rotate(180deg)`}],{duration:700,easing:"cubic-bezier(.65,0,.35,1)"});
  await anim(old,[{opacity:1,transform:"none"},{opacity:0,transform:"translateY(-16px) scale(.98)"}],{duration:300,delay:120});
  const scr=paint(); scrollTop();
  const inn=Promise.all([anim(scr,[{opacity:0,transform:"translateY(24px)"},{opacity:1,transform:"none"}],{duration:420}), staggerIn(scr,80)]);
  await fly;
  document.body.classList.remove("flying");  /* M fades out under the flower that now covers it */
  await wait(260); clone.remove();
  await inn; clearAnims(scr);
}

/* Back to the start: the header flower lifts off the block M and flies back into the hero. */
async function flyHome(dir){
  const mark=$("#mark"), b=mark.getBoundingClientRect();
  await slideOut(dir);
  document.body.classList.add("flying-home");
  const scr=paint(); scrollTop();
  const hero=$("#heroFlower"); hero.style.visibility="hidden";
  const a=hero.getBoundingClientRect();
  const clone=document.createElementNS("http://www.w3.org/2000/svg","svg");
  clone.setAttribute("viewBox","-104 -104 208 208"); clone.innerHTML=flowerArt([]);
  Object.assign(clone.style,{left:a.left+"px",top:a.top+"px",width:a.width+"px",height:a.height+"px",transformOrigin:"50% 50%"});
  fx.appendChild(clone);
  const s=b.width/a.width, dx=(b.left+b.width/2)-(a.left+a.width/2), dy=(b.top+b.height/2)-(a.top+a.height/2);
  const inn=Promise.all([anim(scr,[{opacity:0},{opacity:1}],{duration:380}), staggerIn(scr,120)]);
  requestAnimationFrame(()=>document.body.classList.remove("flying-home"));  /* M fades back in as the flower leaves */
  await anim(clone,[{transform:`translate(${dx}px,${dy}px) scale(${s}) rotate(180deg)`},{transform:"none"}],{duration:720,easing:"cubic-bezier(.65,0,.35,1)"});
  hero.style.visibility=""; clone.remove();
  await inn; clearAnims(scr);
}

/* A colored disc that grows from one rectangle to cover the screen. */
function coverScale(rect){
  const cx=rect.left+rect.width/2, cy=rect.top+rect.height/2, W=innerWidth, H=innerHeight;
  const far=Math.max(Math.hypot(cx,cy),Math.hypot(W-cx,cy),Math.hypot(cx,H-cy),Math.hypot(W-cx,H-cy));
  return far/(rect.width/2)*1.05;
}
function makeDisc(rect,color,opacity=1){
  const d=document.createElement("div");
  Object.assign(d.style,{left:rect.left+"px",top:rect.top+"px",width:rect.width+"px",height:rect.height+"px",borderRadius:"50%",background:color,opacity});
  fx.appendChild(d); return d;
}

/* Flower question to its follow-up: zoom into the biggest-focus petal. */
async function zoomIntoPetal(){
  const d=st.dims[0], svg=$("#picker"), old=stage.firstElementChild;
  const petal=svg.querySelector(`[data-body="${d}"]`), pr=petal.getBoundingClientRect(), sr=svg.getBoundingClientRect();
  const color=PETAL_COLOR[d];
  svg.style.transformOrigin=`${pr.left+pr.width/2-sr.left}px ${pr.top+pr.height/2-sr.top}px`;
  const others=[...old.querySelectorAll("[data-st]")].filter(el=>!el.contains(svg));
  others.forEach(el=>anim(el,[{opacity:1},{opacity:0}],{duration:220}));
  anim(svg,[{transform:"none",opacity:1},{transform:"scale(2.6)",opacity:0}],{duration:620,easing:"cubic-bezier(.6,0,.4,1)"});
  const disc=makeDisc(pr,color,.95);
  await anim(disc,[{transform:"scale(1)",opacity:.95},{transform:`scale(${coverScale(pr)})`,opacity:1}],{duration:640,delay:80,easing:"cubic-bezier(.7,0,.3,1)"});
  const scr=paint(); scrollTop();
  const ph=$("#petalhead"), hr=$("#petalbody").getBoundingClientRect();
  ph.style.opacity="0";
  const tx=(hr.left+hr.width/2)-(pr.left+pr.width/2), ty=(hr.top+hr.height/2)-(pr.top+pr.height/2), s=hr.width/pr.width;
  const shrink=anim(disc,[{transform:`scale(${coverScale(pr)})`,opacity:1},{transform:`translate(${tx}px,${ty}px) scale(${s})`,opacity:.95}],{duration:720,easing:"cubic-bezier(.7,0,.3,1)"});
  const inn=staggerIn(scr,260,50);
  anim($("#dimchip"),[{transform:"translateY(6px)",opacity:0},{transform:"none",opacity:1}],{duration:400,delay:520});
  await shrink; ph.style.opacity=""; disc.remove();
  await inn; clearAnims(scr);
}
/* Back from the follow-up: the petal grows out again and settles into the flower. */
async function zoomOutToFlower(){
  const d=st.dims[0], ph=$("#petalhead"), old=stage.firstElementChild;
  const hr=$("#petalbody").getBoundingClientRect(); ph.style.visibility="hidden";
  [...old.querySelectorAll("[data-st]")].forEach(el=>anim(el,[{opacity:1},{opacity:0}],{duration:200}));
  const disc=makeDisc(hr,PETAL_COLOR[d],.95);
  await anim(disc,[{transform:"scale(1)",opacity:.95},{transform:`scale(${coverScale(hr)})`,opacity:1}],{duration:560,easing:"cubic-bezier(.7,0,.3,1)"});
  const scr=paint(); scrollTop();
  const svg=$("#picker"), petal=svg.querySelector(`[data-body="${d}"]`), pr=petal.getBoundingClientRect(), sr=svg.getBoundingClientRect();
  svg.style.transformOrigin=`${pr.left+pr.width/2-sr.left}px ${pr.top+pr.height/2-sr.top}px`;
  const tx=(pr.left+pr.width/2)-(hr.left+hr.width/2), ty=(pr.top+pr.height/2)-(hr.top+hr.height/2), s=pr.width/hr.width;
  anim(svg,[{transform:"scale(2.6)",opacity:0},{transform:"none",opacity:1}],{duration:680,delay:120,easing:"cubic-bezier(.3,0,.2,1)"}).then(()=>svg.getAnimations().forEach(a=>a.cancel()));
  const shrink=anim(disc,[{transform:`scale(${coverScale(hr)})`,opacity:1},{transform:`translate(${tx}px,${ty}px) scale(${s})`,opacity:0}],{duration:680,easing:"cubic-bezier(.7,0,.3,1)"});
  await Promise.all([shrink, staggerIn(scr,200,40)]); disc.remove(); clearAnims(scr);
}

/* Last question to results: the screen gathers in, cards rise one by one. */
async function toResults(){
  const old=stage.firstElementChild;
  const picked=old.querySelector('.choice[aria-pressed="true"]');
  if(picked) anim(picked,[{transform:"none"},{transform:"scale(1.03)"},{transform:"scale(1)"}],{duration:260});
  await anim(old,[{opacity:1,transform:"none"},{opacity:0,transform:"scale(.94)"}],{duration:300,delay:120,easing:"cubic-bezier(.5,0,.75,0)"});
  const scr=paint(); scrollTop();
  const rf=scr.querySelector(".rhead svg");
  if(rf) [...rf.querySelectorAll(".pg")].forEach((g,i)=>anim(g,[{transform:"scale(0) rotate(-90deg)"},{transform:"none"}],{duration:650,delay:100+i*45,easing:"cubic-bezier(.34,1.4,.5,1)"}));
  await Promise.all([anim(scr,[{opacity:0},{opacity:1}],{duration:300}), staggerIn(scr,150,90,26)]); clearAnims(scr);
}

/* Pick the transition for a move between two screens. */
async function transition(from, to, dir){
  busy=true; clearTimeout(autoTimer);
  try{
    if(reduced()){ await fadeSwap(120); return; }
    if(from==="landing" && to==="role") return await flyToMark();
    if(to==="landing" && from!=="landing") return await flyHome(dir<0?dir:-1);
    if(from==="q2" && to==="q3") return await zoomIntoPetal();
    if(from==="q3" && to==="q2"){ return await zoomOutToFlower(); }
    if(to==="results" && dir>0) return await toResults();
    if(from==="crisis" || to==="crisis"){ await fadeSwap(300); if(to==="q2") bloom(stage.firstElementChild); return; }
    await slideOut(dir);
    if(to==="q2"){ const scr=paint(); scrollTop(); bloom(scr); await Promise.all([anim(scr,[{opacity:0,transform:`translateX(${dir*48}px)`},{opacity:1,transform:"none"}],{duration:380}),staggerIn(scr)]); clearAnims(scr); return; }
    await slideIn(dir);
  } finally { busy=false; }
}

/* ---------- NAVIGATION ---------- */
async function go(delta){
  if(busy) return;
  const from = st.crisis ? "crisis" : st.step;
  if(st.step==="q1" && delta>0){
    if(!st.q1.trim()) st.model=null; /* skipped Q1: no model result */
    else {
      busy=true; let hit;
      try{ hit = await q1Crisis(st.q1); } finally { busy=false; }
      if(st.step!=="q1") return;
      if(hit){ st.crisis=true; st.step="q2"; return transition("q1","crisis",1); }
    }
  }
  let i=STEPS.indexOf(st.step)+delta; i=Math.max(0,Math.min(STEPS.length-1,i));
  if(STEPS[i]===st.step) return;
  st.step=STEPS[i];
  if(st.step==="q4" && st.q3===null) st.step="q3";
  return transition(from, st.step, delta);
}
function autoNext(){ clearTimeout(autoTimer); autoTimer=setTimeout(()=>go(1), reduced()?150:420); }

function setPressed(id){
  stage.querySelectorAll("[data-pick]").forEach(b=>{
    const on = st.step==="q4" ? st.q4.includes(b.dataset.pick)
      : st.step==="role" ? st.role===b.dataset.pick
      : st.step==="q3" ? (b.dataset.pick==="else" ? st.q3==="else" : !!(st.q3&&st.q3!=="else"&&st.q3.id===b.dataset.pick))
      : st.q5===b.dataset.pick;
    b.setAttribute("aria-pressed", on);
  });
  const nx=stage.querySelector('[data-act="next"]');
  if(nx) nx.disabled = !(st.step==="role"?st.role : st.step==="q3"?st.q3 : st.step==="q4"?st.q4.length : st.q5);
  const b=stage.querySelector(`[data-pick="${CSS.escape(id)}"]`);
  if(b && !reduced()) anim(b.querySelector(".tick"),[{transform:"scale(.6)"},{transform:"scale(1.15)"},{transform:"none"}],{duration:320,fill:"none"});
  renderReview();
}

function toggleDim(d){
  const i=st.dims.indexOf(d);
  if(i>=0) st.dims.splice(i,1);
  else if(st.dims.length<3) st.dims.push(d);
  else { /* already three: nudge the petal and explain */
    const c=$(`#picker [data-petal="${d}"]`);
    if(c && !reduced()) anim(c.parentNode,[{transform:"rotate(0)"},{transform:"rotate(3deg)"},{transform:"rotate(-3deg)"},{transform:"rotate(0)"}],{duration:300,fill:"none"});
    const p=$("#peek"); if(p){ p.innerHTML=`<b>You've chosen three</b><span>Tap one of your petals to remove it, then choose another.</span>`; }
    return;
  }
  st.q3=null; updatePicker(); peek(d);
  const c=$(`#picker [data-petal="${d}"]`);
  if(c && !reduced() && i<0) anim(c.parentNode,[{transform:"scale(1)"},{transform:"scale(1.08)"},{transform:"scale(1)"}],{duration:380,fill:"none",easing:"cubic-bezier(.34,1.56,.64,1)"});
}

/* ---------- REVIEWER DRAWER ---------- */
function renderReview(){
  const box=$("#review"); box.hidden=!reviewer; if(!reviewer) return;
  let table="";
  if(st.step==="results" && st.q3 && !st.crisis){
    const all=ranked(), shown=new Set(topResults(all).map(x=>x.r.id));
    table=`<h3>Why these results</h3><p class="small">Highlighted rows are shown. A resource must have a positive reviewed Q3 mapping, then finish within one point of the top score, with a maximum of three.</p>
    <div class="tablewrap"><table><thead><tr><th>Resource</th><th class="num">Q3 points</th><th class="num">Bridge</th><th class="num">Support</th><th class="num">Pace</th><th class="num">Total</th></tr></thead><tbody>
    ${all.map(x=>`<tr class="${shown.has(x.r.id)?'shown':''}"><td>${esc(x.r.name)}</td><td class="num">${x.q3}</td><td class="num">${x.bonus}</td><td class="num">${x.q4}</td><td class="num">${x.q5}</td><td class="num">${x.total.toFixed(2)}</td></tr>`).join("")}
    </tbody></table></div>`;
    const tieBroken = all.some((x,i)=>i>0 && x.q3>0 && x.total===all[i-1].total && x.emo!==all[i-1].emo);
    table+=`<p class="small"><b>On-device tie-break:</b> ${tieBroken?"used to order resources with equal totals.":"not used for this result."} The student's emotions are never shown.</p>`;
  } else table=`<p class="small">Finish the quiz or load a sample case to see the score table.</p>`;
  box.innerHTML=`<div class="dh"><div><p class="eyebrow" style="margin:0">Reviewer mode</p><h2>Rules and sample cases</h2></div><button class="btn line" type="button" data-act="closeReview">Close</button></div>
    <div class="review-purpose"><b>Purpose and boundary</b><p>This prototype serves as a resource navigator and outreach guide. It does not assess, diagnose, provide treatment, monitor a person, or replace a mental health professional.</p></div>
    <div class="formula">total = reviewed Q3 points + bridge bonus + support points + pace fit</div>
    <ul><li><b>Audience gate</b>: removes ineligible resources before scoring. It never adds points.</li>
    <li><b>Q1</b>: is not scored, sent, or stored. A fixed local phrase check can show the safety screen. A small prototype model also reads Q1 on this device: it can add the safety screen (never remove one) and can only order resources with exactly equal totals. No one directly responds to the entry.</li>
    <li><b>Q2</b>: routes the follow-up. The first petal is the primary focus; other petals can create a bridge option.</li>
    <li><b>Q3 exact</b>: 6 points only when the resource is named in the reviewed answer-to-resource table.</li>
    <li><b>Q3 broad</b>: 3 points for an approved broader mapping, including “Something else.”</li>
    <li><b>Bridge</b>: 1 extra point only when the resource is explicitly approved for both parts of that bridge.</li>
    <li><b>Q4 support</b>: 2 points for a selected support type; “Not sure” gives a neutral 1 point.</li>
    <li><b>Q5 pace</b>: 0 to 1 point. “Right now” favors help available immediately.</li>
    <li><b>Output gate</b>: Q3 must be positive. Results within 1 point of the top score appear, up to 3; exact ties use the on-device emotion fit for tagged resources, then resource name.</li></ul>
    <h3>Fixed prototype values</h3>
    <div class="cfg rule-values">
      <div><b>${CFG.EXACT}</b><span>Exact Q3</span></div><div><b>${CFG.BROAD}</b><span>Broad Q3</span></div>
      <div><b>+${CFG.BRIDGE_BONUS}</b><span>Bridge</span></div><div><b>${CFG.SUPPORT}</b><span>Support</span></div>
      <div><b>0–1</b><span>Pace</span></div><div><b>${CFG.CAP}</b><span>Max shown</span></div>
    </div>
    <h3>Sample cases from the review packet</h3>
    <div class="cases">${CASES.map(c=>`<button class="btn line" type="button" data-case="${c.n}">${c.n}. ${esc(c.label)}</button>`).join("")}</div>
    ${table}
    <p class="small"><b>Norms messaging:</b> the public prototype uses qualitative language only. Add a numeric statement such as “1 in 3” only after U-M approves the source, population, wording, owner, and review date.</p>
    <p class="small"><b>Content governance:</b> nominate one staff ambassador or subject-matter reviewer for each well-being dimension to review its questions, mappings, resource details, and future norms language.</p>
    <p class="small">The mapping table, bridge rules, weights, resource inventory, and crisis wording are prototype values for professional review. Checking happens only in this browser; nothing typed is sent or saved.</p>`;
}
function setReviewer(on){
  reviewer=on; $("#reviewBtn").setAttribute("aria-pressed",on); document.body.classList.toggle("reviewing",on);
  renderReview();
  if(on && !reduced()) anim($("#review"),[{transform:"translateX(100%)"},{transform:"none"}],{duration:380,fill:"none"});
  if(!on) $("#reviewBtn").focus();
}
function loadCase(c){
  clearTimeout(autoTimer);
  st = S0(); st.role=c.role; st.dims=[...c.dims]; st.q4=[...c.q4]; st.q5=c.q5;
  st.q3 = c.q3==="else" ? "else" : q3Options().find(x=>x.id===c.q3)||null;
  if(c.crisis){ st.q1="(sample crisis-language entry)"; st.step="q2"; st.crisis=true; } else st.step="results";
  if(innerWidth<1180) setReviewer(false);
  busy=true; fadeSwap(180).finally(()=>{busy=false; focusHead();});
}

/* ---------- HELP SHEET ---------- */
function openHelp(){
  const s=$("#sheet");
  s.innerHTML=`<div class="screen care"><h2 id="sheetTitle">Support is available right now</h2>${crisisLines()}
    <p class="small">Numbers to be verified against official pages before launch.</p>
    <div class="nav"><span></span><button class="btn primary" type="button" data-close>Close</button></div></div>`;
  s.hidden=false; s.querySelector("[data-close]").focus();
  if(!reduced()){ anim(s,[{opacity:0},{opacity:1}],{duration:200,fill:"none"}); anim(s.firstElementChild,[{transform:"translateY(40px)",opacity:0},{transform:"none",opacity:1}],{duration:380,fill:"none"}); }
}
function closeHelp(){ $("#sheet").hidden=true; $("#helpBtn").focus(); }

/* ---------- EVENTS ---------- */
document.addEventListener("click",e=>{
  const hit=e.target.closest("#picker .hit");
  if(hit){ toggleDim(hit.dataset.dim); return; }
  const t=e.target.closest("button"); if(!t) return;
  if(t.id==="helpBtn") return openHelp();
  if(t.id==="reviewBtn") return setReviewer(!reviewer);
  if(t.dataset.close!==undefined) return closeHelp();
  if(t.dataset.case) return loadCase(CASES.find(c=>c.n==t.dataset.case));
  const act=t.dataset.act;
  if(act==="closeReview") return setReviewer(false);
  if(act==="next") return go(1);
  if(act==="back") return go(-1);
  if(act==="home"){ if(busy||st.step==="landing"&&!st.crisis) return; st=S0(); return transition("x","landing",-1); }
  if(act==="continue"){ if(busy) return; st.crisis=false; st.step="q2"; return transition("crisis","q2",1); }
  if(act==="restart"){ if(busy) return; st=S0(); return transition("results","landing",-1); }
  if(act==="browse"){
    if(busy) return;
    const from=st.step; st.role=st.role||"pns"; st.step="directory";
    return transition(from,"directory",1);
  }
  if(t.dataset.primary){ const d=t.dataset.primary; st.dims=[d,...st.dims.filter(x=>x!==d)]; st.q3=null; updatePicker(); peek(d); return; }
  if(t.dataset.dim){ toggleDim(t.dataset.dim); return; }
  if(t.dataset.pick!==undefined && !busy){ const id=t.dataset.pick;
    if(st.step==="role"){ st.role=id; setPressed(id); autoNext(); }
    else if(st.step==="q3"){ st.q3 = id==="else" ? "else" : q3Options().find(x=>x.id===id); setPressed(id); autoNext(); }
    else if(st.step==="q4"){ if(id==="unsure") st.q4 = st.q4.includes("unsure")?[]:["unsure"];
      else { st.q4=st.q4.filter(x=>x!=="unsure"); st.q4 = st.q4.includes(id)?st.q4.filter(x=>x!==id):[...st.q4,id]; } setPressed(id); }
    else if(st.step==="q5"){ st.q5=id; setPressed(id); autoNext(); }
  }
});
document.addEventListener("keydown",e=>{
  if(e.key==="Escape"){ if(!$("#sheet").hidden) return closeHelp(); if(reviewer) return setReviewer(false); }
  const hit=e.target.closest&&e.target.closest("#picker .hit");
  if(hit && (e.key==="Enter"||e.key===" ")){ e.preventDefault(); toggleDim(hit.dataset.dim); }
  if(hit && /^Arrow/.test(e.key)){ e.preventDefault();
    const hs=[...document.querySelectorAll("#picker .hit")], i=hs.indexOf(hit), n=(e.key==="ArrowRight"||e.key==="ArrowDown")?1:-1;
    hs[(i+n+hs.length)%hs.length].focus(); }
});
/* Hovering or focusing a petal outlines it on the flower and describes it beside the flower. */
function hoverPetal(d){
  const svg=$("#picker"); if(!svg) return;
  svg.querySelectorAll(".hov").forEach(el=>el.classList.remove("hov"));
  if(d) svg.querySelectorAll(`[data-ol="${d}"],[data-petal="${d}"],[data-lbl="${d}"]`).forEach(el=>el.classList.add("hov"));
}
document.addEventListener("pointerover",e=>{ const h=e.target.closest&&e.target.closest("#picker .hit"); if(h){ peek(h.dataset.dim); hoverPetal(h.dataset.dim); } });
document.addEventListener("focusin",e=>{ const h=e.target.closest&&e.target.closest("#picker .hit"); if(h){ peek(h.dataset.dim); hoverPetal(h.dataset.dim); } });
document.addEventListener("focusout",e=>{ if(e.target.closest&&e.target.closest("#picker .hit")) hoverPetal(null); });
document.addEventListener("pointerout",e=>{ if(e.target.closest&&e.target.closest("#picker") && !(e.relatedTarget&&e.relatedTarget.closest&&e.relatedTarget.closest("#picker .hit"))){ peek(st.dims[0]); hoverPetal(null); } });
document.addEventListener("change",e=>{
  if(e.target.id==="roleEdit"){ st.role=e.target.value; paint(); }
});
$("#sheet").addEventListener("click",e=>{ if(e.target.id==="sheet") closeHelp(); });

const setBarH=()=>document.documentElement.style.setProperty("--barh",$(".bar").offsetHeight+2+"px");
setBarH(); addEventListener("resize",setBarH);

/* first paint */
const first=paint();
if(!reduced()) staggerIn(first,100,70).then(()=>clearAnims(first));
})();
