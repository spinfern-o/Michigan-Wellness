import { useRef } from 'react'

const reduced = typeof window !== 'undefined' && window.matchMedia('(prefers-reduced-motion: reduce)').matches

// Glass card with a subtle pointer tilt (max 4deg) for depth.
export function Glass({ tone = 'dark', className = '', children, tilt = true, ...rest }) {
  const ref = useRef(null)
  const move = (e) => {
    if (!tilt || reduced) return
    const r = ref.current.getBoundingClientRect()
    const x = (e.clientX - r.left) / r.width - 0.5
    const y = (e.clientY - r.top) / r.height - 0.5
    ref.current.style.transform = `rotateX(${-y * 4}deg) rotateY(${x * 4}deg) translateZ(0)`
  }
  const leave = () => { if (ref.current) ref.current.style.transform = '' }
  return (
    <div ref={ref} onMouseMove={move} onMouseLeave={leave} className={`glass glass-${tone} ${className}`} {...rest}>
      <div className="relative">{children}</div>
    </div>
  )
}

const BASE = {
  navy: 'bg-navy',
  cream: 'bg-cream',
  maize: 'bg-maize',
}
const BLOBS = {
  navy: [['#1f6f6b', 0.55], ['#ffcb05', 0.28], ['#3a5a9a', 0.6]],
  cream: [['#ffcb05', 0.35], ['#9cc9c4', 0.5], ['#c9d4ea', 0.7]],
  maize: [['#fff3b0', 0.8], ['#f59e0b', 0.35], ['#ffffff', 0.6]],
}

// Soft mesh-gradient backdrop; `seed` shifts the blobs per slide so they drift between slides.
export function Backdrop({ variant, seed = 0 }) {
  const [a, b, c] = BLOBS[variant]
  const s = (n) => ((seed * 37 + n * 53) % 100) - 50
  return (
    <div className={`absolute inset-0 overflow-hidden ${BASE[variant]}`} aria-hidden>
      <div className="blob" style={{ width: 900, height: 900, left: -200, top: -300, background: a[0], opacity: a[1], transform: `translate(${s(1) * 3}px, ${s(2) * 2}px)` }} />
      <div className="blob" style={{ width: 800, height: 800, right: -200, bottom: -300, background: b[0], opacity: b[1], transform: `translate(${s(3) * 3}px, ${s(4) * 2}px)` }} />
      <div className="blob" style={{ width: 700, height: 700, left: 700, top: 300, background: c[0], opacity: c[1], transform: `translate(${s(5) * 3}px, ${s(6) * 2}px)` }} />
    </div>
  )
}
