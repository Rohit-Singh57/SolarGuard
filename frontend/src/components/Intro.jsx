import { useCallback, useEffect, useMemo, useState } from 'react'
import scanPanels from '../assets/media/scan_panels.json'
import scanSrc from '../assets/media/scan.webp'
import sunriseSrc from '../assets/media/sunrise.webp'
import { Emblem } from './Brand'

/* Cinematic opening, shown once per browser session (never to users who ask for reduced
   motion). Click, Enter, Escape or Space skip it.

   Shot 1  a rooftop array at sunrise: slow camera push, the sun breaking through the palms
           with an anamorphic flare.
   Shot 2  the inspection: a scan line passes over a second rooftop and the panel outlines
           that the SOLARGUARD pipeline actually found in this photo draw in behind it
           (scan_panels.json, exported from run_pipeline; a few messy outlines left out).
   Title   the picture dims, the mark and SOLARGUARD resolve, the letterbox opens. */
const KEY = 'sg-intro-seen'
const LENGTH_MS = 8400
const SCAN_AR = 16 / 9            // scan.webp is 1600 x 900
const VB_H = 100 / SCAN_AR        // SVG view box: 100 wide

function shouldPlay() {
  try {
    if (window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) return false
    return !sessionStorage.getItem(KEY)
  } catch {
    return true
  }
}

const timecode = (ms) => {
  const s = Math.floor(ms / 1000)
  const f = Math.floor(((ms % 1000) / 1000) * 24)
  return `00:00:${String(s).padStart(2, '0')}:${String(f).padStart(2, '0')}`
}

export default function Intro() {
  const [phase, setPhase] = useState(() => (shouldPlay() ? 'playing' : 'done'))
  const [elapsed, setElapsed] = useState(0)

  // outlines in view-box units, each drawn when the scan line reaches its centre
  const panels = useMemo(
    () =>
      scanPanels.map((p) => {
        const pts = p.q.map(([x, y]) => [x * 100, y * VB_H])
        const cy = p.q.reduce((s, [, y]) => s + y, 0) / p.q.length
        const delay = 3.75 + Math.max(0, (cy - 0.16) / 1.09) * 1.9
        return { ...p, points: pts.map((v) => v.join(',')).join(' '), delay }
      }),
    [],
  )

  const finish = useCallback(() => {
    setPhase((p) => (p === 'playing' ? 'leaving' : p))
    try {
      sessionStorage.setItem(KEY, '1')
    } catch {
      /* private mode: the intro may play again, which is fine */
    }
  }, [])

  useEffect(() => {
    if (phase === 'playing') {
      const start = performance.now()
      let raf = requestAnimationFrame(function tick(now) {
        setElapsed(now - start)
        raf = requestAnimationFrame(tick)
      })
      const t = setTimeout(finish, LENGTH_MS)
      const key = (e) => ['Escape', 'Enter', ' '].includes(e.key) && finish()
      window.addEventListener('keydown', key)
      return () => {
        cancelAnimationFrame(raf)
        clearTimeout(t)
        window.removeEventListener('keydown', key)
      }
    }
    if (phase === 'leaving') {
      const t = setTimeout(() => setPhase('done'), 900)
      return () => clearTimeout(t)
    }
  }, [phase, finish])

  if (phase === 'done') return null
  const found = panels.filter((p) => elapsed / 1000 >= p.delay + 0.2).length
  return (
    <div
      className={`intro ${phase === 'leaving' ? 'leaving' : ''}`}
      style={{ '--bar': 'clamp(28px, calc((100vh - 100vw / 2.39) / 2), 14vh)' }}
      onClick={finish}
      role="presentation"
    >
      {/* shot 1 */}
      <div className="cover shot1" style={{ '--ar': 4 / 3 }}>
        <div className="push">
          <img src={sunriseSrc} alt="" />
          <div className="sun-glow" />
          <div className="streak" />
          <div className="ghost g1" />
          <div className="ghost g2" />
          <div className="ghost g3" />
        </div>
      </div>

      {/* shot 2 */}
      <div className="cover shot2" style={{ '--ar': SCAN_AR }}>
        <div className="push">
          <img src={scanSrc} alt="" />
          <svg viewBox={`0 0 100 ${VB_H}`} preserveAspectRatio="none" aria-hidden="true">
            {panels.map((p) => (
              <polygon key={p.code} className="panel-outline" points={p.points} pathLength="1" style={{ '--d': `${p.delay}s` }} />
            ))}
          </svg>
          <div className="scanline" />
        </div>
      </div>
      <div className="frame" />

      <div className="hud tl">
        <span className="rec" />
        SolarGuard · field camera &nbsp; {timecode(elapsed)}
      </div>
      <div className="hud tr">
        Panels detected
        <span className="big tabular">{String(found).padStart(2, '0')}</span>
      </div>
      <div className="hud bl">
        Detection <b>✓</b> &nbsp; Classification <b>{found ? `${found} normal` : '…'}</b>
      </div>

      <div className="title">
        <Emblem className="mark" />
        <h1 aria-label="SOLARGUARD">Solarguard</h1>
        <div className="rule" />
        <p>AI solar farm health inspection</p>
      </div>

      <div className="grain" />
      <div className="vignette" />
      <div className="bar top" />
      <div className="bar bottom" />
      <button
        type="button"
        className="skip"
        onClick={(e) => {
          e.stopPropagation()
          finish()
        }}
      >
        Skip intro
      </button>
    </div>
  )
}
