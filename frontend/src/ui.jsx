/* Shared labels, colours and small building blocks. */
import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'

export const CLASS_LABEL = {
  normal: 'Normal',
  soiled: 'Soiled / Dust',
  physical_damage: 'Physical damage',
  hotspot: 'Hotspot / Electrical',
  shading: 'Shading',
  unknown: 'Unknown',
}
export const CLASS_COLOR = {
  normal: '#16a34a',
  soiled: '#b08968',
  physical_damage: '#c2410c',
  hotspot: '#dc2626',
  shading: '#64748b',
  unknown: '#9ca3af',
}
export const LEVELS = ['healthy', 'low', 'medium', 'high', 'critical', 'unknown']
export const LEVEL_COLOR = {
  healthy: '#16a34a',
  low: '#eab308',
  medium: '#f97316',
  high: '#dc2626',
  critical: '#7e22ce',
  unknown: '#9ca3af',
}
// badge text colours: lighter versions of the severity colours, readable on the dark theme
export const LEVEL_TEXT = { healthy: '#4ade80', low: '#facc15', medium: '#fb923c', high: '#f87171', critical: '#c084fc', unknown: '#cbd5e1' }
export const MODE_LABEL = { rgb: 'RGB only', thermal: 'Thermal only', fusion: 'RGB + thermal fusion' }
export const TREND_LABEL = { new: 'New', worse: 'Worse ↑', better: 'Better ↓', same: 'Same' }

export const cap = (s) => (s ? s.charAt(0).toUpperCase() + s.slice(1) : '')
export const pct = (v, digits = 0) => (v == null ? '–' : `${(v * 100).toFixed(digits)}%`)
export const fmtDate = (d) =>
  d ? new Date(d).toLocaleString(undefined, { day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit' }) : '–'

export function LevelBadge({ level }) {
  return (
    <span
      className="inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold"
      style={{ background: `${LEVEL_COLOR[level] ?? '#9ca3af'}1f`, color: LEVEL_TEXT[level] ?? '#e7ece9' }}
    >
      <span className="h-1.5 w-1.5 rounded-full" style={{ background: LEVEL_TEXT[level] ?? '#e7ece9' }} />
      {cap(level)}
    </span>
  )
}

export function ClassTag({ value }) {
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap">
      <span className="h-2.5 w-2.5 rounded-full" style={{ background: CLASS_COLOR[value] }} />
      {CLASS_LABEL[value] ?? value}
    </span>
  )
}

/** Small arrow in a circle (top-right of a card). */
export function ArrowIcon({ className = 'h-4 w-4' }) {
  return (
    <svg viewBox="0 0 16 16" className={className} fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" aria-hidden="true">
      <path d="M5 11 L11 5 M6 5 H11 V10" />
    </svg>
  )
}

export function Card({ title, children, className = '', action, to, onOpen }) {
  const arrow = to ? (
    <Link to={to} className="icon-btn" aria-label={`Open ${typeof title === 'string' ? title : ''}`}>
      <ArrowIcon />
    </Link>
  ) : onOpen ? (
    <button type="button" className="icon-btn" onClick={onOpen} aria-label="Open">
      <ArrowIcon />
    </button>
  ) : null
  return (
    <section className={`glass glass-edge animate-rise rounded-[26px] p-5 sm:p-6 ${className}`}>
      {(title || action || arrow) && (
        <div className="mb-5 flex flex-wrap items-center justify-between gap-3">
          {title && <h2 className="text-[15px] font-semibold tracking-tight text-white">{title}</h2>}
          <div className="flex items-center gap-2">
            {action}
            {arrow}
          </div>
        </div>
      )}
      {children}
    </section>
  )
}

/** Big number tile. ``unit`` is drawn small after the value, like "1,248 kWh". */
export function Stat({ label, value, unit, hint, color, to }) {
  return (
    <div className="glass glass-edge animate-rise group relative overflow-hidden rounded-[26px] p-5 sm:p-6">
      <div className="flex items-start justify-between gap-3">
        <p className="text-[15px] font-semibold tracking-tight text-white">{label}</p>
        {to && (
          <Link to={to} className="icon-btn -mr-1 -mt-1" aria-label={`Open ${label}`}>
            <ArrowIcon />
          </Link>
        )}
      </div>
      <p className="tabular mt-5 text-4xl font-bold tracking-tight" style={{ color: color ?? '#fff' }}>
        {value}
        {unit && <span className="ml-1 text-base font-semibold text-zinc-400">{unit}</span>}
      </p>
      {hint && <p className="mt-2 text-sm text-zinc-400">{hint}</p>}
    </div>
  )
}

export function Button({ variant = 'primary', className = '', ...props }) {
  const styles = {
    primary: 'btn-sun hover:brightness-105 hover:-translate-y-px active:translate-y-0 disabled:opacity-40 disabled:hover:translate-y-0',
    secondary: 'border border-white/10 bg-white/[0.05] text-zinc-100 hover:border-white/20 hover:bg-white/10 disabled:text-zinc-500',
    danger: 'border border-rose-400/30 bg-rose-500/10 text-rose-300 hover:bg-rose-500/20 disabled:text-rose-300/40',
  }
  return (
    <button
      type="button"
      {...props}
      className={`rounded-full px-5 py-2.5 text-sm font-semibold transition-all duration-200 disabled:cursor-not-allowed ${styles[variant]} ${className}`}
    />
  )
}

export function ErrorBox({ children }) {
  if (!children) return null
  return (
    <p role="alert" className="animate-fade rounded-2xl border border-rose-400/25 bg-rose-500/10 px-4 py-2.5 text-sm text-rose-200">
      {children}
    </p>
  )
}

export function Loading({ text = 'Loading…' }) {
  return (
    <div className="flex flex-col items-center gap-3 py-16 text-sm text-zinc-400" role="status">
      <span className="relative h-9 w-9">
        <span className="absolute inset-0 rounded-full border-2 border-white/10" />
        <span className="absolute inset-0 animate-spin rounded-full border-2 border-transparent border-t-lime-400" />
      </span>
      {text}
    </div>
  )
}

export function Empty({ children }) {
  return <p className="rounded-[26px] border border-dashed border-white/12 bg-white/[0.02] p-10 text-center text-sm text-zinc-400">{children}</p>
}

export const inputClass =
  'w-full rounded-2xl border border-white/[0.08] bg-ink-900/80 px-4 py-2.5 text-sm text-zinc-100 outline-none transition placeholder:text-zinc-500 focus:border-lime-400/60 focus:ring-4 focus:ring-lime-400/10'

/** Page heading with an optional breadcrumb line above and subtitle below. */
export function PageTitle({ crumb, title, subtitle, children }) {
  return (
    <div className="animate-rise flex flex-wrap items-end justify-between gap-4">
      <div className="min-w-0">
        {crumb && <div className="mb-2 text-sm text-zinc-400">{crumb}</div>}
        <h1 className="text-3xl font-bold tracking-tight text-white sm:text-4xl">{title}</h1>
        {subtitle && <div className="mt-2 text-sm text-zinc-400">{subtitle}</div>}
      </div>
      {children && <div className="flex flex-wrap gap-2">{children}</div>}
    </div>
  )
}

/** Pill tab bar. tabs = [[id, label], ...] */
export function Tabs({ tabs, value, onChange, label }) {
  return (
    <div role="tablist" aria-label={label} className="inline-flex flex-wrap gap-1 rounded-full border border-white/[0.07] bg-white/[0.03] p-1">
      {tabs.map(([id, text]) => (
        <button
          key={id}
          type="button"
          role="tab"
          aria-selected={value === id}
          onClick={() => onChange(id)}
          className={`rounded-full px-4 py-1.5 text-sm font-medium transition-all ${
            value === id ? 'bg-lime-400 text-ink-950 shadow-[0_6px_20px_-8px_rgba(217,239,43,0.6)]' : 'text-zinc-400 hover:bg-white/5 hover:text-white'
          }`}
        >
          {text}
        </button>
      ))}
    </div>
  )
}

export function Field({ label, children, hint }) {
  return (
    <label className="block text-sm">
      <span className="mb-2 block text-xs font-medium text-zinc-400">{label}</span>
      {children}
      {hint && <span className="mt-1.5 block text-xs text-zinc-500">{hint}</span>}
    </label>
  )
}

/** Load data for a page: returns { data, error, loading, reload }. */
export function useLoad(loader, deps = []) {
  const [state, setState] = useState({ data: null, error: null, loading: true })
  const [tick, setTick] = useState(0)
  useEffect(() => {
    let live = true
    setState((s) => ({ ...s, loading: true, error: null }))
    loader()
      .then((data) => live && setState({ data, error: null, loading: false }))
      .catch((error) => live && setState({ data: null, error, loading: false }))
    return () => {
      live = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [...deps, tick])
  return { ...state, reload: () => setTick((t) => t + 1) }
}
