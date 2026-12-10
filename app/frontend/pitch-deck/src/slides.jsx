import { Glass } from './Glass.jsx'
import Flower from './Flower.jsx'

// All copy comes from the Pitch Companion and Build Brief (Nov 1, 2026), Parts A and B.
// Placeholders the team must fill before presenting are wrapped in [brackets].

const Eyebrow = ({ children, dark }) => (
  <p className={`text-[22px] font-semibold uppercase tracking-[0.18em] mb-5 ${dark ? 'text-maize' : 'text-teal'}`}>{children}</p>
)
const Title = ({ children, className = '' }) => (
  <h2 className={`font-serif font-medium text-[84px] leading-[1.02] tracking-[-0.015em] mb-12 ${className}`}>{children}</h2>
)
const CardHead = ({ children }) => <h3 className="text-[30px] font-semibold tracking-[-0.01em] mb-3">{children}</h3>
const Body = ({ children, className = '' }) => <p className={`text-[24px] leading-[1.4] opacity-85 ${className}`}>{children}</p>
const Strip = ({ children }) => (
  <Glass tone="navy" className="px-12 py-8 mt-10" tilt={false}>
    <p className="text-[32px] font-medium tracking-[-0.01em]">{children}</p>
  </Glass>
)
const Arrow = () => <div className="text-[56px] text-navy/40 self-center" aria-hidden>→</div>

function Table({ head, rows, cols, size = 22 }) {
  return (
    <Glass tone="light" tilt={false} className="overflow-hidden">
      <table className="w-full text-left" style={{ fontSize: size }}>
        <thead>
          <tr className="border-b border-navy/15">
            {head.map((h, k) => <th key={k} className="px-8 py-5 text-[18px] uppercase tracking-[0.14em] text-teal font-semibold" style={{ width: cols?.[k] }}>{h}</th>)}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, k) => (
            <tr key={k} className="border-b border-navy/8 last:border-0">
              {r.map((c, j) => <td key={j} className={`px-8 py-[14px] align-top leading-snug ${j === 0 ? 'font-semibold' : 'opacity-85'}`}>{c}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </Glass>
  )
}

export const slides = [
  // 0
  {
    title: 'Introduction', bg: 'navy',
    say: '“We’d like your support to add a short tool that helps people find the right resource.”',
    notes: [
      'Purpose: within thirty seconds, say who we are, who we are talking to, and what we want.',
      'Say plainly what we want: support to add a short tool to the Well-Being offerings.',
      'Introduce team names and roles. Fill in the meeting date placeholder before presenting.',
      'Thank the room for their time.',
    ],
    render: () => (
      <div className="h-full grid grid-cols-[1fr_auto] items-center gap-16 text-white">
        <div>
          <Eyebrow dark>A proposal to the Well-being Collective action team</Eyebrow>
          <h1 className="font-serif font-medium text-[118px] leading-[0.98] tracking-[-0.02em] mb-10">
            Making Michigan’s well-being resources <em className="text-maize">easy to find.</em>
          </h1>
          <Glass tone="dark" className="inline-block px-10 py-7" tilt={false}>
            <div className="grid grid-cols-2 gap-x-14 gap-y-2 text-[22px]">
              <span><b>Nathanael</b> · Pitch Lead</span>
              <span><b>Arjun</b> · Quiz &amp; Product Design</span>
              <span><b>JD</b> · Resource Mapping &amp; Content</span>
              <span><b>Larry</b> · AI Safety &amp; Risk</span>
            </div>
            <p className="mt-4 text-[20px] text-white/60">[Meeting date]</p>
          </Glass>
        </div>
        <Flower size={640} />
      </div>
    ),
  },
  // 1
  {
    title: 'Core message', bg: 'maize',
    say: '“Our story has two parts: the problem is that resources are scattered; the answer is one easy entry point that makes people feel they matter.”',
    notes: [
      'Purpose: state the emotional heart of the pitch. Everyone should feel they matter at Michigan.',
      'The story in one sentence: great resources, scattered and hard to see; one easy front door.',
      'Connect to Mattering at Michigan, which is already on the Collective’s site. We are offering a tool that delivers it, not a new idea.',
      'Make clear this is about people, not technology.',
    ],
    render: () => (
      <div className="h-full flex flex-col justify-center text-navy">
        <Eyebrow>Mattering at Michigan</Eyebrow>
        <p className="font-serif font-medium text-[132px] leading-[1] tracking-[-0.02em] max-w-[1500px]">
          Everyone should feel they matter at Michigan.
        </p>
        <Glass tone="light" className="mt-14 px-12 py-8 self-start max-w-[1300px]" tilt={false}>
          <p className="text-[32px] leading-snug">Michigan’s resources are great, but they’re scattered and hard to see. <b>What’s missing is one easy front door.</b></p>
        </Glass>
      </div>
    ),
  },
  // 2
  {
    title: 'The problem', bg: 'cream',
    say: '“The resources are excellent. They’re just hard to find by need.”',
    notes: [
      'Purpose: show the findability problem is real, using their own page, without criticizing it. The marketing and communications team may own this page.',
      'Credit the resources first: the information is strong; the path takes insider knowledge.',
      '24 entries across two separate lists (about 13 for students, 11 for employees). Verify the count right before presenting.',
      'Organized by office name (Trotter/MESA, Ombuds, SSD, SAPAC…), not by need. You need to know where to look.',
      'The page leads with mental health (wellness coaching, CAPS, FASCCO), while Michigan’s model has eight dimensions.',
      'Students get a list of offices; employees get a list of topics.',
      'Crisis information sits inside card text; no 988 visible.',
      'Source: Tools & Resources page printout dated Nov 1, 2026.',
    ],
    render: () => (
      <div className="text-navy">
        <Eyebrow>The problem</Eyebrow>
        <Title>Excellent resources.<br />A path that takes insider knowledge.</Title>
        <div className="grid grid-cols-3 gap-8">
          {[
            ['24', 'entries in two lists', 'About 13 for students and 11 for employees, and each group gets a different list style.'],
            ['By office', 'not by need', 'If you don’t already know the office name, you’re unlikely to find it.'],
            ['1 of 8', 'dimensions leads', 'The page opens with mental health, and crisis information sits inside the card text.'],
          ].map(([big, sub, body]) => (
            <Glass key={big} tone="light" className="p-10">
              <p className="font-serif text-[88px] leading-none tracking-[-0.02em]">{big}</p>
              <p className="text-[26px] font-semibold text-teal mt-2 mb-4">{sub}</p>
              <Body>{body}</Body>
            </Glass>
          ))}
        </div>
        <Strip>The information is strong. Finding it by need is the hard part.</Strip>
        <p className="mt-5 text-[17px] text-navy/55">Source: Well-being Collective Tools &amp; Resources page, reviewed November 1, 2026.</p>
      </div>
    ),
  },
  // 3
  {
    title: 'The answer: one easy front door', bg: 'cream',
    say: '“One button. A few questions. A few options that fit.”',
    notes: [
      'Purpose: introduce the product in plain terms and show the entry point.',
      'A short quiz built on Michigan’s eight dimensions. It offers suggestions with alternatives and never tells anyone what to do.',
      'For Ann Arbor students and employees. No account.',
      'An add-on to the Well-Being offerings: nothing is replaced.',
      'Matches by need and pace, not by office name.',
      'The quiz has no name; the button reads “Click here to find the right resource for you.”',
      'Be ready for: how is this different from the Michigan App’s Well-Being tab (Nature Rx, goals)? We match by need and pace across all eight dimensions, and we would be an add-on to that tab.',
      'Experience Rx and the Institute for Social Prescribing: we help people find existing resources. Confirm positioning with the Collective before the meeting.',
      'The live prototype is shown on a device; no walk-through slides.',
    ],
    render: () => (
      <div className="text-navy">
        <Eyebrow>The answer</Eyebrow>
        <Title>One easy front door.</Title>
        <div className="grid grid-cols-[1fr_820px] gap-16 items-center">
          <ul className="space-y-6 text-[30px] leading-snug">
            {[
              'A short quiz built on Michigan’s eight dimensions',
              'Options and alternatives, never directives',
              'For Ann Arbor students and employees, with no account',
              'An add-on to the Well-Being offerings that replaces nothing',
              'Matches by need and pace, not by office name',
            ].map((t) => (
              <li key={t} className="flex gap-5"><span className="mt-[14px] h-3 w-3 shrink-0 rounded-full bg-maize ring-4 ring-maize/30" />{t}</li>
            ))}
          </ul>
          <Glass tone="light" className="p-12">
            <p className="text-[18px] uppercase tracking-[0.16em] text-teal font-semibold mb-3">Well-Being · Tools &amp; Resources</p>
            <div className="h-4 w-3/4 rounded-full bg-navy/10 mb-3" />
            <div className="h-4 w-1/2 rounded-full bg-navy/10 mb-10" />
            <div className="rounded-2xl bg-navy text-white text-center text-[30px] font-semibold py-7 px-6 shadow-[0_20px_40px_-15px_rgba(15,35,65,.6),inset_0_1px_0_rgba(255,255,255,.25)]">
              Click here to find the right resource for you
            </div>
            <p className="text-center text-[18px] text-navy/60 mt-5">Nothing you enter is saved.</p>
          </Glass>
        </div>
      </div>
    ),
  },
  // 4
  {
    title: 'How it works', bg: 'cream',
    say: 'Walk the table; do not read it. The prototype is on hand.',
    notes: [
      'Purpose: make the quiz feel short, safe and non-clinical.',
      'Q1 is optional. Two small on-device models read it, one for crisis language and one for emotion; nothing is stored. Q2: up to three dimensions, one biggest focus. Choosing dimensions does not change the score. Q3: tailored follow-up. Q4: support type. Q5: pace.',
      '“Something else” is a button. People still answer Q4 and Q5 and get browse-by-dimension results with an explanatory message.',
      'No offices are named in any question.',
      'Do not claim a completion time until real users have been timed.',
      'The official dimension explainer says the dimensions overlap by design, which is why blends exist.',
    ],
    render: () => (
      <div className="text-navy">
        <Eyebrow>How it works</Eyebrow>
        <Title className="mb-8">A screener, then five plain questions.</Title>
        <Table
          head={['Step', 'What we ask', 'How it is used']}
          cols={['13%', '50%', '37%']}
          size={21}
          rows={[
            ['Who are you?', 'Undergraduate · Graduate/professional · Faculty · Staff · Michigan Medicine employee · Student and employee · Prefer not to say', 'Filters by audience only. Not stored.'],
            ['Q1', 'How are you today? (optional, 1–2 sentences)', 'Not stored. Read on your device for crisis language and emotion.'],
            ['Q2', 'What’s taking up the most room right now? Choose up to 3, and mark one as your biggest focus.', 'Routing only. Does not change the score.'],
            ['Q3', 'A short, neutral follow-up for the biggest focus, always with a “Something else” button', 'Scored, and carries the most weight.'],
            ['Q4', 'What kind of support sounds good? Talk to someone · On my own · Connect with people · Practical help · Not sure', 'Scored.'],
            ['Q5', 'How soon would you like to get started? Right now · This week · Just exploring', 'Scored. We ask about pace, not severity.'],
            ['Results', 'Up to three options, each with how it differs, and browse-all is always available', 'No office is named in any question.'],
          ]}
        />
      </div>
    ),
  },
  // 5
  {
    title: 'How a recommendation is made', bg: 'cream',
    say: '“Fixed rules decide what you see. Two small models on your device add crisis checks and break ties between equal matches.”',
    notes: [
      'Purpose: answer “how does a person get from answers to a recommendation, and who validated that?”',
      'Every resource carries tags: dimension, sub-topic, support type, speed, audience, campus.',
      'Score = a fixed, weighted match of the Q3, Q4 and Q5 answers against those tags. Q3 carries the most weight. The weights are placeholders to set with reviewers.',
      'Dimensions chosen in Q2 route the questions but do not change the score.',
      'Ties: show all near-equal matches, up to three, each with a one-line difference.',
      'Fallback for “Something else”: browse by dimension, with an explanation.',
      'Why we need help: a mis-scored Q3 could point someone to the wrong resource.',
      'Be honest about validation: review by professionals is something we are asking for, not something we have.',
    ],
    render: () => (
      <div className="text-navy">
        <Eyebrow>How a recommendation is made</Eyebrow>
        <Title>Fixed rules decide what you see.</Title>
        <div className="grid grid-cols-[380px_auto_1fr_auto_440px] gap-6 items-stretch">
          <div className="flex flex-col gap-4">
            {[['Q3', 'Follow-up answer', 'most weight'], ['Q4', 'Support type', ''], ['Q5', 'Pace', '']].map(([q, l, w]) => (
              <Glass key={q} tone="light" className="px-7 py-5">
                <div className="flex items-baseline gap-4">
                  <span className="font-serif text-[40px] text-teal">{q}</span>
                  <span className="text-[24px] font-semibold">{l}</span>
                  {w && <span className="ml-auto text-[17px] text-navy/60 whitespace-nowrap">{w}</span>}
                </div>
              </Glass>
            ))}
          </div>
          <Arrow />
          <Glass tone="navy" className="p-10 flex flex-col justify-center">
            <CardHead>Tag matching</CardHead>
            <Body>Each resource is tagged once by dimension, sub-topic, support type, speed, audience, campus and emotion. The score is a fixed, written-down weighted match of your answers. The emotion estimated from Q1 only breaks ties between equally scored resources, and the same inputs always give the same results.</Body>
            <p className="mt-5 text-[19px] text-maize">The weights are placeholders, to be set with professional reviewers.</p>
          </Glass>
          <Arrow />
          <Glass tone="maize" className="p-10 flex flex-col justify-center">
            <CardHead>Up to 3 options</CardHead>
            <Body>“These all fit what you told us. Here’s how they differ.” Browse by dimension and see-all are always available.</Body>
          </Glass>
        </div>
        <div className="grid grid-cols-3 gap-8 mt-10">
          {[
            ['Q2 only routes', 'The dimensions you pick change which questions you see. They never change the score.'],
            ['Ties are shown', 'Near-equal matches all appear, up to three, each with a one-line difference.'],
            ['Every result is a suggestion', 'Alternatives are always visible. Crisis resources never depend on the quiz.'],
          ].map(([h, b]) => (
            <div key={h} className="border-t-2 border-navy/15 pt-5">
              <p className="text-[26px] font-semibold mb-2">{h}</p>
              <Body className="text-[21px]">{b}</Body>
            </div>
          ))}
        </div>
      </div>
    ),
  },
  // 6
  {
    title: 'Safety', bg: 'cream',
    say: 'Lead with: “Nothing in this tool writes text.” Then crisis handling.',
    notes: [
      'Purpose: put the room’s biggest worry to rest. Nothing in this tool can say the wrong thing.',
      'Fixed rules decide every recommendation; two small on-device models break ties and add a crisis check, and the tool never talks.',
      'Every word is pre-written and reviewed, so the tool cannot affirm self-harm or say anything unexpected.',
      'Crisis language in Q1 triggers a fixed screen with 988, CAPS and emergency resources, and the person can continue. A crisis link is on every screen. Detection is a backstop, not a guarantee. Say so plainly.',
      'A permanent note under the Q1 box: “This box isn’t read or answered by anyone. If you need help now, call or text 988.”',
      'Options, never directives. No severity labels, no diagnosis, and a short disclaimer.',
      'Minimal data: nothing is stored in the MVP. Later data only if a privacy review allows it.',
      'Reviews we are asking for: clinical, privacy, legal (FERPA, health data), IT security, and counsel sign-off. We are not lawyers; present these as questions, not approvals.',
      'The on-device models never write text, and emotion only breaks ties between equally scored resources. Neither model has been tested on U-M data yet. Later growth: retraining on U-M data, more questions, anonymous trends.',
      'On-device checking of Q1: the prototype owner must confirm this is buildable before we claim it. [Verify]',
      'Keep exact data-handling detail for the notes and Q&A; the slide stays general on that point, as decided.',
    ],
    render: () => (
      <div className="text-navy">
        <Eyebrow>Safety</Eyebrow>
        <Title className="mb-10">Nothing in this tool can say the wrong thing.</Title>
        <div className="grid grid-cols-3 gap-7">
          {[
            ['Fixed rules decide', 'Every recommendation is a weighted lookup. Small models on your device break ties between equal matches and add a crisis check; they never write text.'],
            ['Every word is pre-written', 'Every word is written and reviewed ahead of time. Nothing is generated on the fly.'],
            ['Crisis screen', 'Crisis language in Q1 shows a fixed screen with 988, CAPS and emergency help. The person can continue.'],
            ['Help on every screen', 'Detection is a backstop, not a guarantee, so a crisis link is always visible.'],
            ['Options, not orders', 'No “you should,” no severity labels and no diagnosis, and a short disclaimer says it isn’t a substitute for care.'],
            ['Reviews we’re asking for', 'Clinical, privacy, legal (FERPA, health data, state AI-in-mental-health laws), IT security and counsel sign-off.'],
          ].map(([h, b]) => (
            <Glass key={h} tone="light" className="p-8">
              <CardHead>{h}</CardHead>
              <Body className="text-[22px]">{b}</Body>
            </Glass>
          ))}
        </div>
        <Strip>Two small models run on your device. They flag crisis language and estimate emotion from Q1, they never write a reply, and nothing you type leaves your device.</Strip>
      </div>
    ),
  },
  // 7
  {
    title: 'Resources and upkeep', bg: 'cream',
    say: '“We don’t copy anything. We point to each unit’s own page.”',
    notes: [
      'Purpose: answer “how do things stay accurate, and who maintains them?”',
      'Fields recorded: resource and unit; audience; campus; dimension(s); sub-topic tags; support type; speed; a one-line “how it differs”; official link; whether a U-M login is required; last-reviewed date; where it was found.',
      'Link out, never copy. Each entry is identified by the resource itself, with no named contacts.',
      'Review whenever new resources are added and every few months. The student team is accountable for the cadence, and units own their own pages.',
      'Automated checks flag dead links. Entries past their review date are flagged or hidden. Units can send corrections through an update-request form.',
      'Crisis numbers are the one exception: they are stored directly so they appear instantly, and reviewed more often. Verify them against CAPS, SAPAC and 988 before launch.',
      'Login-required destinations (for example the MHealthy portal) are marked before the person clicks.',
      'MVP uses resources on the Collective’s site. All-of-campus Spiritual and Environmental resources come later (Trotter interfaith page, Religious & Spiritual Life, Spiritual Care Services, Nature Rx, A Breath of Fresh Air). JD to confirm which are linked from the Collective’s site.',
    ],
    render: () => (
      <div className="text-navy">
        <Eyebrow>Resources and upkeep</Eyebrow>
        <Title>We point to each unit’s own page.</Title>
        <div className="grid grid-cols-2 gap-8">
          <Glass tone="light" className="p-10">
            <CardHead>What we record for each resource</CardHead>
            <div className="flex flex-wrap gap-3 mt-5">
              {['Resource & unit', 'Audience', 'Campus', 'Dimensions', 'Sub-topics', 'Support type', 'Speed', 'How it differs', 'Official link', 'Login required?', 'Last reviewed', 'Where found'].map((t) => (
                <span key={t} className="rounded-full bg-white/70 border border-navy/10 px-5 py-2 text-[21px] shadow-[inset_0_1px_0_rgba(255,255,255,.9)]">{t}</span>
              ))}
            </div>
            <Body className="mt-6 text-[22px]">No named contacts. Each entry is identified by the resource itself.</Body>
          </Glass>
          <Glass tone="light" className="p-10">
            <CardHead>How it stays accurate</CardHead>
            <ul className="space-y-4 text-[23px] leading-snug mt-4 opacity-90">
              <li><b>Link out, never copy</b>, so details can’t go stale in our copy</li>
              <li><b>Reviewed</b> whenever new resources are added, and every few months</li>
              <li><b>Automated link checks</b>, with overdue entries flagged or hidden</li>
              <li><b>An update-request form</b> so units can send corrections</li>
              <li><b>Crisis numbers</b> are stored directly and reviewed more often</li>
              <li><b>Login-required links</b> are marked before you click</li>
            </ul>
          </Glass>
        </div>
        <Strip>The MVP uses the Collective’s site. Campus-wide Spiritual and Environmental resources come next.</Strip>
      </div>
    ),
  },
  // 8
  {
    title: 'Who it serves', bg: 'cream',
    say: '“The same front door whether you study here or work here.”',
    notes: [
      'Purpose: show this is for everyone who studies or works at Ann Arbor, and that it is anonymous.',
      'The seven screener options are listed on the left. “Prefer not to say” and “Student and employee” show both sets of resources.',
      'Role-aware wording for Work and career, Financial and Intellectual. For students, Work and career means academics, major and career direction. For employees it means the workplace.',
      'No login; answers are not stored; nothing is tied to a U-M account. This matters most for employees who may worry an employer could see their answers.',
      'Some destinations (for example the MHealthy portal) require a U-M login, and results say so.',
      'Today students see offices and employees see topics; this gives both the same front door. MHealthy gets a discoverable front door.',
      'Growth: alumni, other audiences, sister campuses.',
    ],
    render: () => (
      <div className="text-navy">
        <Eyebrow>Who it serves</Eyebrow>
        <Title className="text-[72px]!">The same front door, whether you study or work here.</Title>
        <div className="grid grid-cols-[560px_1fr] gap-12">
          <Glass tone="light" className="p-10">
            <p className="text-[18px] uppercase tracking-[0.16em] text-teal font-semibold mb-5">Which describes you?</p>
            <ul className="space-y-3 text-[25px]">
              {['Undergraduate student', 'Graduate or professional student', 'Faculty', 'Staff', 'Michigan Medicine employee', 'Student and employee', 'Prefer not to say'].map((a) => (
                <li key={a} className="flex items-center gap-4"><span className="h-6 w-6 rounded-full border-2 border-navy/30 bg-white/60" />{a}</li>
              ))}
            </ul>
          </Glass>
          <div className="grid grid-rows-3 gap-6">
            {[
              ['Anonymous by design', 'There’s no login and nothing is tied to a U-M account. Answers aren’t stored.'],
              ['Role-aware wording', 'Work and career, Financial and Intellectual are worded for students or for employees, and the employee path is built around MHealthy.'],
              ['Honest about logins', 'When a destination needs a U-M login, such as the MHealthy portal, the result says so before you click.'],
            ].map(([h, b]) => (
              <Glass key={h} tone="light" className="px-10 py-7">
                <CardHead>{h}</CardHead>
                <Body className="text-[22px]">{b}</Body>
              </Glass>
            ))}
          </div>
        </div>
      </div>
    ),
  },
  // 9
  {
    title: 'Why us, why now', bg: 'navy',
    say: 'Keep “why us” short. The room judges the product.',
    notes: [
      'Purpose: answer the two questions the room will ask, briefly.',
      'Why us: undergraduates and graduate students on one team, closest to the problem. Faculty and staff are welcome to join. Skills across CS, business (Ross), dual degrees and computer engineering.',
      'Why now: the 2026–27 Year of Human Health and Well-Being; the action teams launched November 2025; Mattering at Michigan; new campus well-being investment, including the Hadley Family Recreation & Well-Being Center.',
      'No proof points are claimed beyond the prototype. Do not invent any.',
      'Grants tied to the theme year: keep this general until we have names.',
      'Do not say “two theme years” until the source is confirmed.',
    ],
    render: () => (
      <div className="text-white">
        <Eyebrow dark>Why us, why now</Eyebrow>
        <Title>The right people, at the right moment.</Title>
        <div className="grid grid-cols-2 gap-10">
          <Glass tone="dark" className="p-12">
            <h3 className="font-serif text-[56px] text-maize mb-6">Why us</h3>
            <ul className="space-y-5 text-[27px] leading-snug text-white/90">
              <li>Undergraduates and graduate students on one team, so we know both sides of the student body</li>
              <li>We’re closest to the problem, and faculty and staff are welcome to join</li>
              <li>Computer science, business (Ross), dual degrees and computer engineering</li>
            </ul>
          </Glass>
          <Glass tone="dark" className="p-12">
            <h3 className="font-serif text-[56px] text-maize mb-6">Why now</h3>
            <ul className="space-y-5 text-[27px] leading-snug text-white/90">
              <li>2026–27 is the Year of Human Health and Well-Being</li>
              <li>The Collective’s action teams launched in November 2025</li>
              <li>Mattering at Michigan is already part of the Collective’s message</li>
              <li>New well-being investment, including the Hadley Family Recreation &amp; Well-Being Center</li>
            </ul>
          </Glass>
        </div>
      </div>
    ),
  },
  // 10
  {
    title: 'Roadmap and long-term vision', bg: 'cream',
    say: '“Start small and safe. Grow with the people who use it.”',
    notes: [
      'Purpose: show how the project grows and adapts and what it will need, without dates.',
      'Growth points log: deeper question bank; sister campuses and wider audiences; safer uses of the Q1 reflection; retraining the on-device classifier on U-M data once CAPS-reviewed examples exist; anonymous trends only; a feedback form; all-of-campus Spiritual and Environmental resources.',
      'What we will need from people: reviewers, privacy and legal guidance, the app team, and local teams.',
      'Student turnover: a documented handoff and a recruiting plan for new student maintainers. Units own their own pages. (The team still needs to confirm this.)',
      'How we keep adapting: reviews when new resources arrive and every few months, and a feedback form later.',
    ],
    render: () => (
      <div className="text-navy">
        <Eyebrow>Roadmap</Eyebrow>
        <Title className="mb-8 text-[72px]!">Start small and safe. Grow with the people who use it.</Title>
        <Table
          head={['Stage', 'What it is', 'Gate before moving on']}
          cols={['20%', '50%', '30%']}
          size={22}
          rows={[
            ['1 · MVP', 'Quiz and suggestions for Ann Arbor students and employees on the Tools & Resources page. It runs on fixed rules plus two small on-device models, and stores nothing.', 'Clinical review; privacy and legal review; action team approval'],
            ['2 · Michigan App', 'The same tool, added to the app’s Well-Being tab. Anonymous usage data and a feedback form, if privacy review allows.', 'App team agreement; privacy sign-off'],
            ['3 · Deeper', 'A bigger question bank, all-of-campus resources and more audiences. Growth is retraining on U-M data, more questions and anonymous trends.', 'Usage evidence; clinician-validated test data'],
            ['4 · Beyond Ann Arbor', 'Flint and Dearborn, then peer institutions with less funding.', 'Local resource lists; partner buy-in'],
          ]}
        />
        <Strip>Long-term vision: a reusable framework any university can adopt, so a school with less funding doesn’t have to start from scratch.</Strip>
      </div>
    ),
  },
  // 11
  {
    title: 'What we need from you', bg: 'maize',
    say: '“We’re asking for your support in building this and integrating it.”',
    notes: [
      'Purpose: close with a clear, answerable ask.',
      '1. Approval to integrate: the Tools & Resources page now, the Michigan App’s Well-Being tab later.',
      '2. Healthcare professionals (CAPS or similar) to review the questions, scoring and crisis phrase list, so we do not score it wrong.',
      '3. Privacy, legal and IT guidance (FERPA, health data, hosting).',
      'Later: the Michigan App team, and Flint and Dearborn teams for local resource lists.',
      'No university sponsor is requested. We expect to be integrated through team approval.',
      'Before the meeting: decide our minimum and stretch outcomes for integration, and run at least one full dry run.',
    ],
    render: () => (
      <div className="text-navy">
        <Eyebrow>The ask</Eyebrow>
        <Title>Your support to build and integrate this.</Title>
        <div className="grid grid-cols-3 gap-8">
          {[
            ['1', 'Approval to integrate', 'Start on the Tools & Resources page, then move to the Michigan App’s Well-Being tab.'],
            ['2', 'Professional review', 'Introductions to CAPS or similar professionals to review our questions, scoring and crisis phrase list.'],
            ['3', 'Privacy, legal & IT guidance', 'Guidance on FERPA, health data and hosting before anything launches.'],
          ].map(([n, h, b]) => (
            <Glass key={n} tone="light" className="p-10 bg-cream/70!">
              <p className="font-serif text-[96px] leading-none text-navy/25 mb-4">{n}</p>
              <CardHead>{h}</CardHead>
              <Body className="text-[23px]">{b}</Body>
            </Glass>
          ))}
        </div>
        <p className="mt-12 text-[26px]"><b>Later:</b> the Michigan App team, and the Flint and Dearborn teams for their local resource lists. <b>We aren’t requesting a sponsor.</b></p>
      </div>
    ),
  },
  // 12 backup
  {
    title: 'Backup: safety questions', bg: 'cream',
    say: 'Only open if asked.',
    notes: [
      'Who validated the questions? They are going to be reviewed by professionals. We are asking for introductions to do that.',
      'What if a resource is out of date? We link to each unit’s own page, and reviews happen when new resources are added and every few months.',
      'Legal reviews: FERPA, health-data rules, accessibility, IT security and counsel sign-off. These are questions for counsel, not approvals we hold.',
      'How is this different from the Michigan App’s Well-Being tab? We match by need and pace across all eight dimensions, and we would be an add-on to that tab.',
      'Experience Rx and the Institute for Social Prescribing: we help people find existing resources. Confirm positioning with the Collective before the meeting.',
      'What happens when you graduate? It stays student-run with a documented handoff and recruiting of new maintainers. Units own their own pages.',
    ],
    render: () => (
      <div className="text-navy">
        <Eyebrow>Backup · Safety questions</Eyebrow>
        <Title className="mb-8">Short answers to hard questions.</Title>
        <Table
          head={['Question', 'Answer']}
          cols={['34%', '66%']}
          size={22}
          rows={[
            ['What happens when someone types something alarming?', 'A fixed, pre-written screen with 988 and CAPS appears. The tool never writes a reply, so it can’t affirm self-harm.'],
            ['How is this not ChatGPT making decisions?', 'It isn’t a chatbot. Two small classifiers on your device score Q1, a published scoring table decides, emotion only breaks ties, and nothing generates text.'],
            ['AI is too agreeable on health topics.', 'That risk comes from generative AI, which we don’t use. Our models output scores, never words.'],
            ['What if the detection misses something?', 'It can. That’s why a crisis link is on every screen, a permanent note sits under the box, and professionals review the phrase list and the model’s test cases.'],
            ['What do you store?', 'Nothing in the MVP. There are no accounts and no saved answers.'],
            ['Is this medical advice?', 'No. It doesn’t diagnose or assess severity. It points to existing university resources.'],
          ]}
        />
      </div>
    ),
  },
  // 13 backup
  {
    title: 'Backup: follow-up questions', bg: 'cream',
    say: 'Only open if asked.',
    notes: [
      'Purpose: show what a Q3 follow-up looks like for four dimensions.',
      'Blends: the side dimensions picked in Q2 add up to two bridge options. One bridge option per family: Body and surroundings (Physical, Environmental); Inner life (Mental and emotional, Spiritual); Connection (Social); Livelihood and growth (Financial, Work and career, Intellectual).',
      'For example, if Financial is the biggest focus and another dimension is also chosen, the same core options appear plus “Managing money alongside how I’m doing.”',
      'Writing load: eight core banks plus about eight hand-written bridges, around 16 pieces of writing, not 56 combinations.',
      'Wording is a draft that needs clinical review. Social, Spiritual, Work and career and Intellectual are still to be written.',
    ],
    render: () => (
      <div className="text-navy">
        <Eyebrow>Backup · Follow-up questions</Eyebrow>
        <Title className="mb-10">What a follow-up looks like.</Title>
        <div className="grid grid-cols-2 gap-7">
          {[
            ['Financial', ['Paying for school or housing', 'Day-to-day money', 'Planning ahead']],
            ['Physical', ['Sleep', 'Food and eating', 'Movement', 'Medical care', 'Alcohol, tobacco or other substances', 'Sexual health']],
            ['Environmental', ['My living situation', 'Spaces on campus', 'Climate and the planet']],
            ['Mental and emotional', ['Stress or workload', 'Mood', 'Something that happened recently', 'Not sure how to describe it']],
          ].map(([d, opts]) => (
            <Glass key={d} tone="light" className="px-9 py-7">
              <CardHead>{d}</CardHead>
              <div className="flex flex-wrap gap-2.5">
                {[...opts, 'Something else'].map((o) => (
                  <span key={o} className={`rounded-full px-4 py-1.5 text-[19px] border ${o === 'Something else' ? 'border-dashed border-navy/40 text-navy/70' : 'bg-white/70 border-navy/10'}`}>{o}</span>
                ))}
              </div>
            </Glass>
          ))}
        </div>
        <p className="mt-8 text-[22px] text-navy/70">These are drafts pending clinical review. Bridge options are added when other dimensions are also chosen. Four dimensions are still to be written.</p>
      </div>
    ),
  },
]

export const BACKUP_START = 12
