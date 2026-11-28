/* SOLARGUARD brand pieces: the mark (a sun rising behind a tilted solar panel), the word mark
   and the page backdrop (dark, faint green glow, film grain). */

export function Emblem({ className = 'h-8 w-8' }) {
  return (
    <svg viewBox="0 0 32 32" className={className} aria-hidden="true">
      <circle cx="22.5" cy="9.5" r="6" fill="#d9ef2b" />
      <path d="M3.5 28 L9.6 14.5 H28.5 L22.4 28 Z" fill="#f4f7f5" stroke="#050706" strokeWidth="1.6" strokeLinejoin="round" />
      <path d="M6.6 21.2 H25.5 M13.4 14.5 L7.5 28 M19.3 14.5 L13.3 28 M25 14.5 L19 28" stroke="#050706" strokeWidth="1.3" />
    </svg>
  )
}

export function Wordmark({ className = '' }) {
  return <span className={`font-display font-bold tracking-tight text-white ${className}`}>SolarGuard</span>
}

export function Backdrop() {
  return (
    <div className="backdrop" aria-hidden="true">
      <div className="grain" />
    </div>
  )
}

/** Graded photograph used as a hero background (photo credit in the footer). */
export function Photo({ src, className = 'absolute', position = 'center' }) {
  return (
    <div className={`photo inset-0 ${className}`} aria-hidden="true">
      <img src={src} alt="" style={{ objectPosition: position }} />
    </div>
  )
}

export const PHOTO_CREDIT =
  'Photos: “Solar panels Segmentation”, kharrats-workspace on Roboflow Universe, CC BY 4.0 (colour graded).'
