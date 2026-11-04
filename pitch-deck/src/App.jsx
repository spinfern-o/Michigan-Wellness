import { useEffect, useState } from 'react'
import { slides, BACKUP_START } from './slides.jsx'
import { Backdrop } from './Glass.jsx'

const W = 1920, H = 1080
const printMode = new URLSearchParams(location.search).has('print')
const fromHash = () => Math.min(Math.max(parseInt(location.hash.replace('#/', '')) || 0, 0), slides.length - 1)

function Slide({ s, i }) {
  const dark = s.bg === 'navy'
  return (
    <section className="relative overflow-hidden print-page" style={{ width: W, height: H, perspective: 1600 }} aria-label={`Slide ${i}: ${s.title}`}>
      <Backdrop variant={s.bg} seed={i} />
      <div key={i} className="slide-enter relative h-full px-[120px] pt-[96px] pb-[110px]">{s.render()}</div>
      <footer className={`absolute bottom-10 left-[120px] right-[120px] flex justify-between text-[18px] tracking-wide ${dark ? 'text-white/55' : 'text-navy/55'}`}>
        <span>Well-Being Resource Finder · Proposal to the Well-being Collective action team</span>
        <span>{i >= BACKUP_START ? `Backup ${i - BACKUP_START + 1}` : `${i} / ${BACKUP_START - 1}`}</span>
      </footer>
    </section>
  )
}

export default function App() {
  const [i, setI] = useState(fromHash)
  const [notes, setNotes] = useState(false)
  const [scale, setScale] = useState(1)

  useEffect(() => {
    const go = (n) => { location.hash = `/${Math.min(Math.max(n, 0), slides.length - 1)}` }
    const onKey = (e) => {
      if (['ArrowRight', 'PageDown', ' '].includes(e.key)) { e.preventDefault(); go(fromHash() + 1) }
      else if (['ArrowLeft', 'PageUp'].includes(e.key)) { e.preventDefault(); go(fromHash() - 1) }
      else if (e.key === 'Home') go(0)
      else if (e.key === 'End') go(BACKUP_START - 1)
      else if (e.key.toLowerCase() === 'b') go(BACKUP_START)
      else if (e.key.toLowerCase() === 'n') setNotes((v) => !v)
      else if (e.key.toLowerCase() === 'f') document.fullscreenElement ? document.exitFullscreen() : document.documentElement.requestFullscreen()
    }
    const onHash = () => setI(fromHash())
    window.addEventListener('keydown', onKey)
    window.addEventListener('hashchange', onHash)
    return () => { window.removeEventListener('keydown', onKey); window.removeEventListener('hashchange', onHash) }
  }, [])

  useEffect(() => {
    const fit = () => {
      const availH = window.innerHeight - (notes ? 300 : 0)
      setScale(Math.min(window.innerWidth / W, availH / H))
    }
    fit()
    window.addEventListener('resize', fit)
    return () => window.removeEventListener('resize', fit)
  }, [notes])

  if (printMode) return <div>{slides.map((s, n) => <Slide key={n} s={s} i={n} />)}</div>

  const s = slides[i]
  return (
    <div className="h-full flex flex-col">
      <main className="flex-1 grid place-items-center overflow-hidden">
        <div style={{ width: W * scale, height: H * scale }}>
          <div style={{ width: W, height: H, transform: `scale(${scale})`, transformOrigin: 'top left' }} className="rounded-[4px] overflow-hidden shadow-2xl">
            <Slide s={s} i={i} />
          </div>
        </div>
      </main>
      {notes && (
        <aside className="no-print h-[300px] overflow-y-auto bg-[#0b1526]/95 text-white/90 px-10 py-6 border-t border-white/10 backdrop-blur-xl" aria-label="Speaker notes">
          <div className="flex justify-between text-sm text-white/50 mb-3">
            <span>Speaker notes · Slide {i}: {s.title}</span>
            <span>← → move · N notes · B backups · F fullscreen</span>
          </div>
          <p className="text-maize font-medium mb-3">Say: {s.say}</p>
          <ul className="list-disc pl-5 space-y-1.5 text-[15px] leading-snug">
            {s.notes.map((n, k) => <li key={k}>{n}</li>)}
          </ul>
        </aside>
      )}
      {!notes && <div className="no-print fixed bottom-2 right-3 text-xs text-white/30">N for notes</div>}
    </div>
  )
}
