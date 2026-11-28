import { useEffect, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import api, { downloadFile, errorText } from '../api/client'
import FarmMap from '../components/FarmMap'
import PanelDrawer from '../components/PanelDrawer'
import {
  CLASS_COLOR, CLASS_LABEL, ClassTag, Empty, ErrorBox, LEVELS, LEVEL_COLOR, LEVEL_TEXT, LevelBadge, Loading, MODE_LABEL,
  TREND_LABEL, cap, fmtDate, pct, useLoad,
} from '../ui'

const healthColor = (v) => (v >= 80 ? '#4ade80' : v >= 50 ? '#facc15' : v >= 25 ? '#fb923c' : '#f87171')
const code = (id) => `SG-${String(id).padStart(5, '0')}`

/* ---------- small pieces ---------- */

function Ring({ value }) {
  const r = 44
  const c = 2 * Math.PI * r
  const color = healthColor(value)
  return (
    <div className="relative h-[116px] w-[116px] shrink-0">
      <svg viewBox="0 0 108 108" className="h-full w-full -rotate-90" aria-hidden="true">
        <circle cx="54" cy="54" r={r} fill="none" stroke="rgba(255,255,255,0.07)" strokeWidth="8" />
        <circle cx="54" cy="54" r={r} fill="none" stroke={color} strokeWidth="8" strokeLinecap="round"
          strokeDasharray={c} strokeDashoffset={c * (1 - Math.max(value, 0.5) / 100)} style={{ transition: 'stroke-dashoffset .8s ease' }} />
      </svg>
      <div className="absolute inset-0 grid place-content-center text-center">
        <p className="tabular text-2xl font-bold tracking-tight" style={{ color }}>
          {value.toFixed(0)}
          <span className="text-sm">%</span>
        </p>
        <p className="text-[10px] font-medium uppercase tracking-[0.14em] text-zinc-500">health</p>
      </div>
    </div>
  )
}

function Kpi({ label, value, color, sub }) {
  return (
    <div className="rounded-2xl border border-white/[0.07] bg-white/[0.03] px-3 py-2.5">
      <p className="truncate text-[11px] font-medium uppercase tracking-[0.12em] text-zinc-500">{label}</p>
      <p className="tabular mt-0.5 text-xl font-bold leading-tight" style={{ color: color ?? '#fff' }}>
        {value}
      </p>
      {sub && <p className="truncate text-[11px] text-zinc-500">{sub}</p>}
    </div>
  )
}

/** One stacked bar for the severity levels, with the counts underneath. */
function LevelBar({ counts, total }) {
  const rows = LEVELS.filter((l) => counts[l])
  return (
    <div>
      <div className="flex h-2.5 overflow-hidden rounded-full bg-white/[0.06]">
        {rows.map((l) => (
          <div key={l} title={`${cap(l)}: ${counts[l]}`} style={{ width: `${(counts[l] / Math.max(total, 1)) * 100}%`, background: LEVEL_COLOR[l] }} />
        ))}
      </div>
      <ul className="mt-2.5 flex flex-wrap gap-x-3.5 gap-y-1 text-xs">
        {LEVELS.map((l) => (
          <li key={l} className={`flex items-center gap-1.5 ${counts[l] ? 'text-zinc-200' : 'text-zinc-600'}`}>
            <span className="h-2 w-2 rounded-full" style={{ background: LEVEL_COLOR[l], opacity: counts[l] ? 1 : 0.35 }} />
            {cap(l)}
            <span className="tabular font-semibold">{counts[l] ?? 0}</span>
          </li>
        ))}
      </ul>
    </div>
  )
}

function ClassChips({ counts }) {
  const keys = Object.keys(CLASS_LABEL).filter((c) => counts[c])
  if (!keys.length) return null
  return (
    <div className="flex flex-wrap gap-1.5">
      {keys.map((c) => (
        <span key={c} className="inline-flex items-center gap-1.5 rounded-full border border-white/[0.08] bg-white/[0.03] px-2.5 py-1 text-xs text-zinc-200">
          <span className="h-2 w-2 rounded-full" style={{ background: CLASS_COLOR[c] }} />
          {CLASS_LABEL[c]}
          <span className="tabular font-semibold text-white">{counts[c]}</span>
        </span>
      ))}
    </div>
  )
}

/** Compact panel row for the side lists. */
function PanelRow({ p, rank, onOpen, onHover, active }) {
  return (
    <li>
      <button
        type="button"
        onClick={() => onOpen(p.id)}
        onMouseEnter={() => onHover(p.id)}
        onMouseLeave={() => onHover(null)}
        onFocus={() => onHover(p.id)}
        onBlur={() => onHover(null)}
        className={`group flex w-full items-center gap-3 rounded-2xl border px-3 py-2.5 text-left transition ${active ? 'border-lime-300/40 bg-lime-300/[0.06]' : 'border-transparent hover:border-white/10 hover:bg-white/[0.04]'}`}
      >
        <span
          className="grid h-9 w-9 shrink-0 place-content-center rounded-xl text-xs font-bold"
          style={{ background: `${LEVEL_COLOR[p.severity_level]}26`, color: LEVEL_TEXT[p.severity_level] }}
        >
          {rank ?? p.panel_code}
        </span>
        <span className="min-w-0 flex-1">
          <span className="flex items-center gap-2 text-sm font-medium text-white">
            {rank && <span>{p.panel_code}</span>}
            <span className="truncate text-zinc-300">
              <ClassTag value={p.predicted_class} />
            </span>
          </span>
          <span className="mt-0.5 block truncate text-xs text-zinc-500">
            Row {p.grid_row}, col {p.grid_col} · {pct(p.confidence)} sure{p.trend ? ` · ${TREND_LABEL[p.trend]}` : ''}
            {p.task_status ? ` · ${cap(p.task_status)}` : ''}
          </span>
        </span>
        <span className="flex shrink-0 flex-col items-end gap-1">
          <LevelBadge level={p.severity_level} />
          {p.priority_score ? <span className="tabular text-[11px] text-zinc-500">priority {p.priority_score.toFixed(0)}</span> : null}
        </span>
      </button>
    </li>
  )
}

function PanelList({ rows, onOpen, onHover, hoverId, ranked }) {
  if (!rows.length) return <Empty>Nothing to show.</Empty>
  return (
    <ul className="space-y-1">
      {rows.map((p) => (
        <PanelRow key={p.id} p={p} rank={ranked ? p.rank : undefined} onOpen={onOpen} onHover={onHover} active={hoverId === p.id} />
      ))}
    </ul>
  )
}

function Reports({ inspectionId }) {
  const { data, reload } = useLoad(() => api.get(`/inspections/${inspectionId}/reports`).then((r) => r.data), [inspectionId])
  const [busy, setBusy] = useState(null)
  const [error, setError] = useState(null)
  const make = async (format) => {
    setBusy(format)
    setError(null)
    try {
      const { data: r } = await api.post(`/inspections/${inspectionId}/reports`, null, { params: { format } })
      await downloadFile(r.download_url, `solarguard_${code(inspectionId)}.${format}`)
      reload()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(null)
    }
  }
  const FORMATS = [
    ['pdf', 'PDF report', 'Summary, map, priority list, a section per faulty panel'],
    ['csv', 'CSV table', 'One row per panel, opens in Excel'],
    ['json', 'JSON data', 'Full machine-readable result'],
    ['zip', 'ZIP bundle', 'Everything plus images and heatmaps'],
  ]
  return (
    <div className="space-y-3">
      <ul className="space-y-1.5">
        {FORMATS.map(([f, title, text]) => (
          <li key={f}>
            <button
              type="button"
              onClick={() => make(f)}
              disabled={busy !== null}
              className="group flex w-full items-center gap-3 rounded-2xl border border-white/[0.07] bg-white/[0.03] px-3 py-2.5 text-left transition hover:border-lime-300/40 hover:bg-lime-300/[0.05] disabled:opacity-50"
            >
              <span className="grid h-9 w-9 shrink-0 place-content-center rounded-xl bg-white/[0.06] font-mono text-[10px] font-bold uppercase text-lime-200">{f}</span>
              <span className="min-w-0 flex-1">
                <span className="block text-sm font-medium text-white">{title}</span>
                <span className="block truncate text-xs text-zinc-500">{text}</span>
              </span>
              <span className="text-xs font-semibold text-lime-200">{busy === f ? 'Creating…' : 'Download'}</span>
            </button>
          </li>
        ))}
      </ul>
      <ErrorBox>{error}</ErrorBox>
      {data?.length > 0 && (
        <div>
          <h3 className="mb-1 px-1 text-xs font-semibold uppercase tracking-[0.12em] text-zinc-500">Created earlier</h3>
          <ul className="text-sm">
            {data.map((r) => (
              <li key={r.id} className="flex justify-between border-b border-white/[0.06] px-1 py-1.5">
                <span className="text-zinc-300">
                  {r.format.toUpperCase()} · {fmtDate(r.created_at)}
                </span>
                <button type="button" className="font-medium text-lime-200 hover:underline"
                  onClick={() => downloadFile(r.download_url, `solarguard_${code(inspectionId)}.${r.format}`)}>
                  Again
                </button>
              </li>
            ))}
          </ul>
        </div>
      )}
    </div>
  )
}

/* ---------- map filters ---------- */

const FAULT_LEVELS = ['low', 'medium', 'high', 'critical']
const FAULT_CLASSES = ['hotspot', 'physical_damage', 'soiled', 'shading']
const FILTER_KEY = 'sg-map-filter'
const ALL_FILTER = { levels: LEVELS, classes: FAULT_CLASSES, others: 'off', outlines: true }
const PRESETS = [
  ['all', 'All', { levels: LEVELS, classes: FAULT_CLASSES, others: 'off' }],
  ['faults', 'Faults only', { levels: FAULT_LEVELS, classes: FAULT_CLASSES, others: 'faint' }],
  ['manual', 'Manual check', { levels: ['unknown'], classes: FAULT_CLASSES, others: 'faint' }],
]
const sameSet = (a, b) => a.length === b.length && a.every((x) => b.includes(x))

/** Remembered across inspections (this browser only); falls back to "All". */
function useMapFilter() {
  const [f, setF] = useState(() => {
    try {
      const v = JSON.parse(localStorage.getItem(FILTER_KEY))
      return v && Array.isArray(v.levels) && Array.isArray(v.classes) ? { ...ALL_FILTER, ...v } : ALL_FILTER
    } catch {
      return ALL_FILTER
    }
  })
  const set = (next) => {
    setF(next)
    try {
      localStorage.setItem(FILTER_KEY, JSON.stringify(next))
    } catch {
      /* storage blocked: the filter still works on this page */
    }
  }
  // a panel passes when its level is chosen and, for a fault, its fault type is chosen
  const passes = (p) => f.levels.includes(p.severity_level) && (!FAULT_CLASSES.includes(p.predicted_class) || f.classes.includes(p.predicted_class))
  const isAll = sameSet(f.levels, LEVELS) && sameSet(f.classes, FAULT_CLASSES)
  // with a filter on, the matching panels are drawn bolder ("focus") so they stand out
  const show = (p) => (!f.outlines ? 'off' : passes(p) ? (isAll ? 'on' : 'focus') : f.others)
  return { f, set, passes, show, isAll }
}

function Chip({ on, color, label, n, onClick }) {
  return (
    <button type="button" aria-pressed={on} onClick={onClick}
      className={`inline-flex shrink-0 items-center gap-1.5 rounded-full border px-2.5 py-1 text-xs transition ${on ? 'border-white/15 bg-white/[0.07] text-white' : 'border-white/[0.06] text-zinc-500 hover:text-zinc-300'}`}>
      <span className="h-2 w-2 rounded-full" style={{ background: color, opacity: on ? 1 : 0.35 }} />
      {label}
      <span className="tabular font-semibold">{n}</span>
    </button>
  )
}

function FilterBar({ filter, levelCounts, classCounts }) {
  const { f, set } = filter
  const toggle = (key, v) => set({ ...f, [key]: f[key].includes(v) ? f[key].filter((x) => x !== v) : [...f[key], v] })
  const preset = PRESETS.find(([, , p]) => sameSet(f.levels, p.levels) && sameSet(f.classes, p.classes))?.[0]
  const classes = FAULT_CLASSES.filter((c) => classCounts[c])
  return (
    <div className="space-y-2 px-4 pb-2.5">
      <div className="flex flex-wrap items-center gap-2">
        <div className="flex items-center gap-1 rounded-full border border-white/10 bg-black/30 p-1 text-xs" role="group" aria-label="Quick filters">
          {PRESETS.map(([k, t, p]) => (
            <button key={k} type="button" aria-pressed={preset === k} onClick={() => set({ ...f, ...p })}
              className={`rounded-full px-3 py-1 font-medium transition ${preset === k ? 'bg-white text-zinc-950' : 'text-zinc-300 hover:text-white'}`}>
              {t}
            </button>
          ))}
        </div>
        {preset !== 'all' && (
          <button type="button" onClick={() => set({ ...f, others: f.others === 'faint' ? 'off' : 'faint' })}
            className="rounded-full border border-white/10 px-3 py-1 text-xs text-zinc-300 transition hover:border-white/20 hover:text-white">
            Other panels: <b className="text-white">{f.others === 'faint' ? 'faint' : 'hidden'}</b>
          </button>
        )}
        <button type="button" aria-pressed={!f.outlines} onClick={() => set({ ...f, outlines: !f.outlines })}
          className="ml-auto rounded-full border border-white/10 px-3 py-1 text-xs text-zinc-300 transition hover:border-white/20 hover:text-white">
          {f.outlines ? 'Hide outlines' : 'Show outlines'}
        </button>
      </div>
      <div className="no-scrollbar flex items-center gap-1.5 overflow-x-auto">
        {LEVELS.filter((l) => levelCounts[l]).map((l) => (
          <Chip key={l} on={f.levels.includes(l)} color={LEVEL_COLOR[l]} label={cap(l)} n={levelCounts[l]} onClick={() => toggle('levels', l)} />
        ))}
        {classes.length > 0 && <span className="mx-1 h-4 w-px shrink-0 bg-white/10" />}
        {classes.map((c) => (
          <Chip key={c} on={f.classes.includes(c)} color={CLASS_COLOR[c]} label={CLASS_LABEL[c]} n={classCounts[c]} onClick={() => toggle('classes', c)} />
        ))}
      </div>
    </div>
  )
}

/* ---------- page ---------- */

export default function Inspection() {
  const { inspectionId } = useParams()
  const [tab, setTab] = useState('priority')
  const [open, setOpen] = useState(null)
  const [hover, setHover] = useState(null)
  const filter = useMapFilter()
  const [view, setView] = useState('map')
  const { data, error, loading, reload } = useLoad(
    () =>
      Promise.all([api.get(`/inspections/${inspectionId}`), api.get(`/inspections/${inspectionId}/map`), api.get(`/inspections/${inspectionId}/priority`)]).then(
        ([i, m, p]) => ({ insp: i.data, map: m.data, priority: p.data }),
      ),
    [inspectionId],
  )
  const pending = data && (data.insp.status === 'queued' || data.insp.status === 'processing')
  useEffect(() => {
    if (!pending) return
    const t = setTimeout(reload, 1500)
    return () => clearTimeout(t)
  }, [pending, data, reload])

  if (loading && !data) return <Loading />
  if (error) return <ErrorBox>{errorText(error)}</ErrorBox>
  const { insp, map, priority } = data
  const crumb = (
    <p className="text-sm text-zinc-400">
      <Link to={`/farms/${insp.farm_id}`} className="hover:text-white hover:underline">
        {insp.farm_name}
      </Link>
      <span className="mx-1.5 text-zinc-600">/</span>
      <span className="text-zinc-500">{code(insp.id)}</span>
    </p>
  )
  if (pending)
    return (
      <div className="space-y-3">
        {crumb}
        <Loading text={`Analysing… ${cap(insp.stage ?? '')} ${insp.progress}%`} />
      </div>
    )
  if (insp.status === 'failed')
    return (
      <div className="space-y-3">
        {crumb}
        <h1 className="font-display text-3xl font-bold tracking-tight text-white">Inspection #{insp.id}</h1>
        <ErrorBox>Image rejected: {insp.error}</ErrorBox>
      </div>
    )

  const faulty = insp.total_panels - insp.healthy_count - insp.unknown_count
  const top = priority.ranked[0]
  const thermal = insp.images.find((im) => im.modality === 'thermal')
  // the lists follow the map filter
  const ranked = priority.ranked.filter(filter.passes)
  const manual = priority.manual_inspection.filter(filter.passes)
  const all = insp.panels.filter(filter.passes)
  const TABS = [
    ['priority', 'Priority', ranked.length],
    ['manual', 'Manual', manual.length],
    ['all', 'All', all.length],
    ['reports', 'Reports'],
  ].filter(([k]) => k !== 'manual' || priority.manual_inspection.length)

  return (
    <div className="space-y-4">
      {/* header */}
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div className="min-w-0">
          {crumb}
          <h1 className="font-display mt-0.5 text-3xl font-bold tracking-tight text-white">Inspection #{insp.id}</h1>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-xs">
          {[MODE_LABEL[insp.mode], fmtDate(insp.created_at), `${insp.total_panels} panel${insp.total_panels === 1 ? '' : 's'}`].map((t) => (
            <span key={t} className="rounded-full border border-white/10 bg-white/[0.04] px-3 py-1.5 text-zinc-300">
              {t}
            </span>
          ))}
          <span className="hidden rounded-full border border-white/10 bg-white/[0.04] px-3 py-1.5 font-mono text-[11px] text-zinc-500 xl:inline">{insp.model_version}</span>
        </div>
      </div>

      {/* workspace: image left, results right; one screen on desktop */}
      <div className="grid gap-4 lg:h-[calc(100vh-12.5rem)] lg:min-h-[560px] lg:grid-cols-[minmax(0,1fr)_400px]">
        {/* image */}
        <section className="glass glass-edge relative flex min-h-[360px] flex-col overflow-hidden rounded-[26px]">
          <div className="flex flex-wrap items-center justify-between gap-2 px-4 pb-2 pt-3.5">
            <div className="flex items-center gap-1 rounded-full border border-white/10 bg-black/30 p-1 text-xs" role="tablist" aria-label="Image">
              {[['map', 'Panel map'], ...(thermal && insp.mode === 'fusion' ? [['thermal', 'Thermal image']] : [])].map(([k, t]) => (
                <button key={k} type="button" role="tab" aria-selected={view === k} onClick={() => setView(k)}
                  className={`rounded-full px-3 py-1 font-medium transition ${view === k ? 'bg-lime-300 text-zinc-950' : 'text-zinc-300 hover:text-white'}`}>
                  {t}
                </button>
              ))}
            </div>
            <p className="text-xs text-zinc-500">Click a panel to open its details</p>
          </div>
          {view === 'map' && <FilterBar filter={filter} levelCounts={insp.level_counts} classCounts={insp.class_counts} />}
          <div className="relative min-h-0 flex-1 px-3 pb-3">
            <div className="h-full min-h-[320px] overflow-hidden rounded-[18px] bg-black/50 ring-1 ring-white/[0.06]">
              {view === 'thermal' && thermal ? (
                <img src={thermal.annotated_url} alt="Annotated thermal image" className="h-full w-full object-contain" />
              ) : (
                <FarmMap map={map} selectedId={open} hoverId={hover} onHover={setHover} onSelect={setOpen} show={filter.show} fill />
              )}
            </div>
            {/* hovered panel */}
            {hover && (() => {
              const p = insp.panels.find((x) => x.id === hover)
              return p ? (
                <div className="glass pointer-events-none absolute bottom-6 left-6 flex items-center gap-3 rounded-2xl px-3.5 py-2 text-sm">
                  <span className="font-semibold text-white">{p.panel_code}</span>
                  <ClassTag value={p.predicted_class} />
                  <LevelBadge level={p.severity_level} />
                </div>
              ) : null
            })()}
          </div>
        </section>

        {/* results */}
        <aside className="flex min-h-0 flex-col gap-4">
          <section className="glass glass-edge rounded-[26px] p-4">
            <div className="flex items-center gap-4">
              <Ring value={insp.health_score} />
              <div className="grid flex-1 grid-cols-2 gap-2">
                <Kpi label="Normal" value={`${insp.healthy_count}/${insp.total_panels}`} color="#4ade80" />
                <Kpi label="Faulty" value={faulty} color={faulty ? '#f87171' : undefined} />
                <Kpi label="Unknown" value={insp.unknown_count} sub="manual check" />
                <Kpi label="Priority" value={top ? top.priority_score.toFixed(0) : '–'} sub={top ? `${top.panel_code} · ${CLASS_LABEL[top.predicted_class]}` : 'No faults'} />
              </div>
            </div>
            <div className="mt-4 space-y-3 border-t border-white/[0.06] pt-3.5">
              <LevelBar counts={insp.level_counts} total={insp.total_panels} />
              <ClassChips counts={insp.class_counts} />
            </div>
          </section>

          <section className="glass glass-edge flex min-h-[320px] flex-1 flex-col overflow-hidden rounded-[26px]">
            <div className="no-scrollbar flex gap-1 overflow-x-auto overflow-y-hidden border-b border-white/[0.06] px-3 pt-3" role="tablist" aria-label="Inspection lists">
              {TABS.map(([k, t, n]) => (
                <button key={k} type="button" role="tab" aria-selected={tab === k} onClick={() => setTab(k)}
                  className={`-mb-px flex shrink-0 items-center gap-1.5 border-b-2 px-2 pb-2.5 pt-1 text-sm font-medium transition ${tab === k ? 'border-lime-300 text-white' : 'border-transparent text-zinc-400 hover:text-zinc-200'}`}>
                  {t}
                  {n != null && <span className={`tabular rounded-full px-1.5 text-[11px] ${tab === k ? 'bg-lime-300/20 text-lime-200' : 'bg-white/[0.06] text-zinc-400'}`}>{n}</span>}
                </button>
              ))}
            </div>
            {!filter.isAll && tab !== 'reports' && (
              <div className="flex items-center justify-between gap-2 px-4 pt-2.5 text-xs text-zinc-400">
                <span>Filtered like the map</span>
                <button type="button" className="font-medium text-lime-200 hover:underline" onClick={() => filter.set({ ...filter.f, ...PRESETS[0][2] })}>
                  Show all
                </button>
              </div>
            )}
            <div className="min-h-0 flex-1 overflow-y-auto p-2.5">
              {tab === 'priority' &&
                (ranked.length ? (
                  <PanelList rows={ranked} ranked onOpen={setOpen} onHover={setHover} hoverId={hover} />
                ) : (
                  <Empty>{priority.ranked.length ? 'No ranked panel matches the filter.' : 'No faults found. Every panel is normal or needs a manual check.'}</Empty>
                ))}
              {tab === 'manual' && <PanelList rows={manual} onOpen={setOpen} onHover={setHover} hoverId={hover} />}
              {tab === 'all' && <PanelList rows={all} onOpen={setOpen} onHover={setHover} hoverId={hover} />}
              {tab === 'reports' && (
                <div className="p-1.5">
                  <Reports inspectionId={insp.id} />
                </div>
              )}
            </div>
          </section>
        </aside>
      </div>

      <p className="text-xs text-zinc-500">
        AI-assisted result: verify faults on site before acting. Thermal severity uses image contrast, not measured temperature.
      </p>
      {open && <PanelDrawer panelId={open} onClose={() => setOpen(null)} onChanged={reload} />}
    </div>
  )
}
