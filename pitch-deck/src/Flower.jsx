// Eight overlapping translucent discs: one per well-being dimension. Not a U-M logo.
const TINTS = ['#ffcb05', '#ffffff', '#7fc4bd', '#ffffff', '#ffcb05', '#ffffff', '#7fc4bd', '#ffffff']

export default function Flower({ size = 620 }) {
  const r = size * 0.22
  const ring = size * 0.2
  const c = size / 2
  return (
    <div className="relative" style={{ width: size, height: size }} aria-hidden>
      {TINTS.map((tint, i) => {
        const a = (i / 8) * Math.PI * 2
        return (
          <div
            key={i}
            className="absolute rounded-full"
            style={{
              width: r * 2, height: r * 2,
              left: c + Math.cos(a) * ring - r, top: c + Math.sin(a) * ring - r,
              background: `radial-gradient(circle at 30% 25%, ${tint}66, ${tint}1a 70%)`,
              border: '1px solid rgb(255 255 255 / 0.4)',
              boxShadow: 'inset 0 2px 1px rgb(255 255 255 / 0.4), 0 20px 50px -20px rgb(0 0 0 / 0.5)',
              backdropFilter: 'blur(6px)',
              mixBlendMode: 'screen',
            }}
          />
        )
      })}
    </div>
  )
}
