import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import api, { errorText } from '../api/client'
import arraySrc from '../assets/media/array.webp'
import { useAuth } from '../auth'
import { Photo } from '../components/Brand'
import PanelDrawer from '../components/PanelDrawer'
import {
  ArrowIcon, Button, CLASS_COLOR, Card, ClassTag, Empty, ErrorBox, Field, LEVEL_COLOR, LEVEL_TEXT, LevelBadge, Loading, MODE_LABEL, Stat,
  TREND_LABEL, cap, fmtDate, inputClass, useLoad,
} from '../ui'

function NewFarm({ onDone }) {
  const [form, setForm] = useState({ name: '', location: '', panel_type: 60 })
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)
  const submit = async (e) => {
    e.preventDefault()
    setBusy(true)
    setError(null)
    try {
      await api.post('/farms', { ...form, location: form.location.trim() || null })
      onDone()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }
  return (
    <form onSubmit={submit} className="grid gap-3 sm:grid-cols-[2fr_2fr_1fr_auto] sm:items-end">
      <Field label="Farm name">
        <input className={inputClass} value={form.name} onChange={(e) => setForm({ ...form, name: e.target.value })} required />
      </Field>
      <Field label="Location (optional)">
        <input className={inputClass} value={form.location} onChange={(e) => setForm({ ...form, location: e.target.value })} />
      </Field>
      <Field label="Panel type">
        <select className={inputClass} value={form.panel_type} onChange={(e) => setForm({ ...form, panel_type: Number(e.target.value) })}>
          <option value={60}>60-cell</option>
          <option value={72}>72-cell</option>
        </select>
      </Field>
      <Button type="submit" disabled={busy}>
        {busy ? 'Adding…' : 'Add farm'}
      </Button>
      {error && (
        <div className="sm:col-span-4">
          <ErrorBox>{error}</ErrorBox>
        </div>
      )}
    </form>
  )
}

// colour of a health score: lime when most panels are normal, through amber to red
const healthColor = (h) => (h >= 90 ? '#d9ef2b' : h >= 75 ? '#facc15' : h >= 50 ? LEVEL_COLOR.medium : LEVEL_COLOR.high)

function ago(d) {
  const m = Math.round((Date.now() - new Date(d).getTime()) / 60000)
  if (m < 60) return [Math.max(m, 1), 'min ago']
  if (m < 60 * 24) return [Math.round(m / 60), 'hr ago']
  return [Math.round(m / 1440), m < 2880 ? 'day ago' : 'days ago']
}

/** Ring gauge with tick marks, like a charge dial. */
function Gauge({ value, size = 168 }) {
  const r = 62
  const c = 2 * Math.PI * r
  const color = healthColor(value)
  return (
    <svg viewBox="0 0 160 160" width={size} height={size} className="shrink-0" role="img" aria-label={`${value.toFixed(1)}% healthy`}>
      {Array.from({ length: 60 }, (_, i) => {
        const a = (i / 60) * 2 * Math.PI
        return (
          <line
            key={i}
            x1={80 + Math.sin(a) * 74}
            y1={80 - Math.cos(a) * 74}
            x2={80 + Math.sin(a) * 78}
            y2={80 - Math.cos(a) * 78}
            stroke={i / 60 < value / 100 ? 'rgba(255,255,255,0.55)' : 'rgba(255,255,255,0.12)'}
            strokeWidth="1.4"
          />
        )
      })}
      <circle cx="80" cy="80" r={r} fill="none" stroke="rgba(255,255,255,0.07)" strokeWidth="9" />
      <circle
        cx="80"
        cy="80"
        r={r}
        fill="none"
        stroke={color}
        strokeWidth="9"
        strokeLinecap="round"
        strokeDasharray={c}
        strokeDashoffset={c * (1 - value / 100)}
        transform="rotate(-90 80 80)"
        style={{ transition: 'stroke-dashoffset 1.4s cubic-bezier(.22,1,.36,1)', filter: `drop-shadow(0 0 8px ${color}88)` }}
      />
      <text x="80" y="80" textAnchor="middle" fill="#fff" fontSize="30" fontWeight="700" letterSpacing="-1">
        {value.toFixed(0)}%
      </text>
      <text x="80" y="100" textAnchor="middle" fill="#9aa39e" fontSize="11">
        healthy
      </text>
    </svg>
  )
}

/** Thin vertical bars coloured by the share of each panel class in an inspection. */
function MiniBars({ counts }) {
  const order = ['normal', 'soiled', 'shading', 'hotspot', 'physical_damage', 'unknown']
  const total = Object.values(counts).reduce((a, b) => a + b, 0) || 1
  const bars = order
    .flatMap((k) => Array.from({ length: Math.round(((counts[k] ?? 0) / total) * 28) }, () => k))
    .slice(0, 28)
  return (
    <div className="flex h-16 items-end gap-[5px]" aria-hidden="true">
      {bars.map((k, i) => (
        <span
          key={i}
          className="grow-y w-[4px] rounded-full"
          style={{
            height: `${38 + ((i * 37) % 62)}%`,
            background: k === 'normal' ? (i % 3 === 0 ? '#d9ef2b' : '#f4f7f5') : CLASS_COLOR[k],
            animationDelay: `${i * 0.025}s`,
          }}
        />
      ))}
    </div>
  )
}

/** Open / scheduled maintenance tasks of critical and high panels, highest priority first. */
function NeedsAttention({ tasks, onOpen }) {
  const { counts, total } = tasks
  const rest = (counts.medium ?? 0) + (counts.low ?? 0) + (counts.unknown ?? 0)
  return (
    <Card
      title="Needs attention"
      action={
        <div className="flex flex-wrap items-center gap-1.5 text-xs">
          {['critical', 'high'].map((l) => (
            <span key={l} className="tabular inline-flex items-center gap-1.5 rounded-full px-2.5 py-1 font-semibold"
              style={{ background: `${LEVEL_COLOR[l]}26`, color: LEVEL_TEXT[l] }}>
              {counts[l] ?? 0} {l}
            </span>
          ))}
          {rest > 0 && <span className="tabular rounded-full bg-white/[0.06] px-2.5 py-1 text-zinc-400">+{rest} lower or unknown</span>}
        </div>
      }
    >
      {tasks.tasks.length === 0 ? (
        <div className="flex items-center gap-3 rounded-2xl border border-white/[0.06] bg-white/[0.02] px-4 py-5">
          <span className="grid h-10 w-10 place-content-center rounded-full bg-lime-300/15 text-lg text-lime-200">✓</span>
          <div>
            <p className="font-semibold text-white">No critical or high-severity panels open</p>
            <p className="text-sm text-zinc-400">Based on each farm’s latest inspection. Resolved tasks are not shown.</p>
          </div>
        </div>
      ) : (
        <>
          <ul className="-mx-2 grid grid-cols-1 gap-1 md:grid-cols-2">
            {tasks.tasks.map((t) => (
              <li key={t.panel_id}>
                <button type="button" onClick={() => onOpen(t.panel_id)}
                  className="group flex w-full items-center gap-3 rounded-2xl px-2 py-2.5 text-left transition hover:bg-white/[0.04]">
                  <span className="grid h-11 w-11 shrink-0 place-content-center rounded-xl text-xs font-bold"
                    style={{ background: `${LEVEL_COLOR[t.severity_level]}26`, color: LEVEL_TEXT[t.severity_level] }}>
                    {t.priority_score.toFixed(0)}
                  </span>
                  <span className="min-w-0 flex-1">
                    <span className="flex items-center gap-2 text-sm font-semibold text-white">
                      {t.panel_code}
                      <span className="truncate font-normal text-zinc-300">
                        <ClassTag value={t.predicted_class} />
                      </span>
                    </span>
                    <span className="block truncate text-xs text-zinc-500">
                      {t.farm_name} · #{t.inspection_id} · {fmtDate(t.date)}
                      {t.trend ? ` · ${TREND_LABEL[t.trend]}` : ''} · {cap(t.status)}
                    </span>
                  </span>
                  <LevelBadge level={t.severity_level} />
                </button>
              </li>
            ))}
          </ul>
          {total > tasks.tasks.length && (
            <p className="mt-2 text-xs text-zinc-500">
              Showing the {tasks.tasks.length} highest priorities of {total}. The rest are in each inspection’s priority list.
            </p>
          )}
        </>
      )}
    </Card>
  )
}

const MIX = [
  ['normal', 'Normal', '#d9ef2b'],
  ['fault', 'Faulty', '#22c55e'],
  ['unknown', 'Unknown', '#6b7280'],
]

export default function Dashboard() {
  const { user } = useAuth()
  const { data, error, loading, reload } = useLoad(async () => {
    const farms = (await api.get('/farms')).data
    const [hist, tasks] = await Promise.all([
      Promise.all(farms.filter((f) => f.inspection_count).map((f) => api.get(`/farms/${f.id}/history`).then((r) => r.data))),
      api.get('/tasks', { params: { limit: 6 } }).then((r) => r.data),
    ])
    return { farms, hist, tasks }
  })
  const [adding, setAdding] = useState(false)
  const [open, setOpen] = useState(null)
  if (loading) return <Loading />
  if (error) return <ErrorBox>{errorText(error)}</ErrorBox>

  const { farms, hist, tasks } = data
  const inspected = farms.filter((f) => f.last_inspection)
  const avg = inspected.length ? inspected.reduce((s, f) => s + f.last_inspection.health_score, 0) / inspected.length : null
  const all = hist
    .flatMap((h) => h.inspections.map((i) => ({ ...i, farm: h.farm_name })))
    .sort((a, b) => new Date(a.created_at) - new Date(b.created_at))
  const latest = all[all.length - 1]
  // panel classes over every farm's latest inspection
  const counts = {}
  hist.forEach((h) => {
    const last = h.inspections[h.inspections.length - 1]
    Object.entries(last?.class_counts ?? {}).forEach(([k, v]) => (counts[k] = (counts[k] ?? 0) + v))
  })
  const panels = Object.values(counts).reduce((a, b) => a + b, 0)
  const mix = { normal: counts.normal ?? 0, unknown: counts.unknown ?? 0 }
  mix.fault = panels - mix.normal - mix.unknown
  const shown = MIX.filter(([k]) => !panels || mix[k])
  const chart = all.slice(-24).map((i) => ({ name: `#${i.id}`, farm: i.farm, panels: i.total_panels, health: i.health_score, date: fmtDate(i.created_at) }))
  const first = user.name.split(' ')[0]
  const when = latest ? ago(latest.created_at) : null

  return (
    <div className="space-y-4 sm:space-y-5">
      {/* ---- hero */}
      <section className="relative overflow-hidden rounded-[32px] border border-white/[0.06]">
        <Photo src={arraySrc} position="50% 35%" />
        <div className="relative grid grid-cols-1 gap-5 p-5 sm:p-9 lg:grid-cols-[1.25fr_1fr] lg:gap-6">
          <div className="flex flex-col justify-between gap-8 py-2 lg:min-h-[340px]">
            <div>
              <h1 className="text-5xl font-bold leading-[1.02] tracking-tight text-white sm:text-6xl">
                Welcome in,
                <br />
                {first}.
              </h1>
              <p className="mt-4 max-w-sm text-base text-zinc-300">Inspect solar farms. Find faults early. Keep every panel producing.</p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <Button onClick={() => setAdding(!adding)} variant={adding ? 'secondary' : 'primary'}>
                {adding ? 'Cancel' : '+ Add farm'}
              </Button>
              {farms[0] && (
                <Link to={`/farms/${farms[0].id}/new`} className="glass-photo rounded-full px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-white/10">
                  New inspection · {farms[0].name}
                </Link>
              )}
            </div>
          </div>
          <div className="grid gap-4 sm:grid-cols-2">
            <div className="glass-photo animate-rise flex flex-col rounded-[26px] p-5" style={{ animationDelay: '0.1s' }}>
              <div className="flex items-start justify-between">
                <p className="text-[15px] font-semibold text-white">Latest inspection</p>
                {latest && (
                  <Link to={`/inspections/${latest.id}`} className="icon-btn" aria-label="Open latest inspection">
                    <ArrowIcon />
                  </Link>
                )}
              </div>
              {latest ? (
                <>
                  <p className="tabular mt-4 text-4xl font-bold tracking-tight text-white">
                    {when[0]}
                    <span className="ml-1 text-sm font-semibold text-zinc-400">{when[1]}</span>
                  </p>
                  <p className="mt-1 truncate text-sm text-zinc-400">
                    {latest.farm} · {latest.total_panels} panels
                  </p>
                  <div className="mt-auto pt-5">
                    <MiniBars counts={latest.class_counts} />
                  </div>
                </>
              ) : (
                <p className="mt-4 text-sm text-zinc-400">No inspection yet.</p>
              )}
            </div>
            <div className="glass-photo animate-rise flex flex-col rounded-[26px] p-5" style={{ animationDelay: '0.18s' }}>
              <p className="text-[15px] font-semibold text-white">Farm health</p>
              <div className="flex flex-1 items-center justify-center py-3">
                {avg == null ? <p className="text-sm text-zinc-400">Not inspected yet</p> : <Gauge value={avg} />}
              </div>
              <p className="text-center text-xs text-zinc-400">Average of each farm’s latest inspection</p>
            </div>
          </div>
        </div>
      </section>

      {adding && (
        <Card title="New farm">
          <NewFarm
            onDone={() => {
              setAdding(false)
              reload()
            }}
          />
        </Card>
      )}

      {/* ---- numbers */}
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="Farms" value={farms.length} hint={`${inspected.length} inspected`} />
        <Stat label="Inspections" value={farms.reduce((s, f) => s + f.inspection_count, 0)} hint={latest ? `Last on ${fmtDate(latest.created_at)}` : 'None yet'} />
        <Stat label="Panels checked" value={panels.toLocaleString()} unit="panels" hint="In each farm’s latest inspection" />
        <div className="glass glass-edge animate-rise rounded-[26px] p-5 sm:p-6">
          <div className="flex items-baseline justify-between gap-2">
            <p className="text-[15px] font-semibold text-white">Panel condition</p>
            <p className="tabular text-sm font-semibold text-zinc-300">{panels ? `${((mix.normal / panels) * 100).toFixed(0)}%` : '–'}</p>
          </div>
          <div className="mt-5 flex gap-1.5 text-xs text-zinc-400">
            {shown.map(([k, label]) => (
              <span key={k} className="tabular min-w-0" style={{ flex: panels ? Math.max(mix[k], panels * 0.18) : 1 }}>
                <b className="block text-sm text-white">{mix[k] ?? 0}</b>
                {label}
              </span>
            ))}
          </div>
          <div className="mt-2 flex h-9 gap-1.5">
            {shown.map(([k, , color], i) => (
              <span
                key={k}
                className="grow-x rounded-full"
                style={{ flex: panels ? Math.max(mix[k], panels * 0.18) : 1, background: panels ? color : 'rgba(255,255,255,0.06)', animationDelay: `${i * 0.12}s` }}
              />
            ))}
          </div>
        </div>
      </div>

      {/* ---- open critical / high tasks */}
      <NeedsAttention tasks={tasks} onOpen={setOpen} />

      {/* ---- history + farms */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-[1.5fr_1fr]">
        <Card title="Panels per inspection" action={chart.length ? <span className="rounded-full bg-white px-3 py-1 text-xs font-semibold text-ink-950">Last {chart.length}</span> : null}>
          {chart.length ? (
            <div className="h-64">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chart} margin={{ top: 4, right: 4, left: -16, bottom: 0 }}>
                  <CartesianGrid vertical={false} />
                  <XAxis dataKey="name" tickLine={false} axisLine={false} fontSize={11} />
                  <YAxis tickLine={false} axisLine={false} fontSize={11} allowDecimals={false} />
                  <Tooltip
                    cursor={{ fill: 'rgba(255,255,255,0.04)' }}
                    formatter={(v) => [v, 'Panels']}
                    labelFormatter={(_, p) => (p?.[0] ? `${p[0].payload.farm} · ${p[0].payload.date} · ${p[0].payload.health.toFixed(0)}% healthy` : '')}
                  />
                  <Bar dataKey="panels" fill="#d9ef2b" radius={[6, 6, 6, 6]} maxBarSize={14} />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <Empty>Run an inspection to see the history here.</Empty>
          )}
        </Card>

        <Card title="Your farms">
          {farms.length === 0 ? (
            <Empty>No farms yet. Add a farm, then upload an image to inspect it.</Empty>
          ) : (
            <ul className="-mx-2 max-h-64 space-y-1 overflow-y-auto pr-1">
              {farms.map((f) => {
                const h = f.last_inspection?.health_score
                return (
                  <li key={f.id}>
                    <Link to={`/farms/${f.id}`} className="group flex items-center gap-3 rounded-2xl px-2 py-2.5 transition hover:bg-white/[0.04]">
                      <span
                        className="tabular grid h-11 w-11 shrink-0 place-items-center rounded-full text-xs font-bold"
                        style={h != null ? { background: `${healthColor(h)}1f`, color: healthColor(h) } : { background: 'rgba(255,255,255,0.05)', color: '#9aa39e' }}
                      >
                        {h != null ? `${h.toFixed(0)}%` : 'New'}
                      </span>
                      <span className="min-w-0 flex-1">
                        <span className="block truncate font-semibold text-white">{f.name}</span>
                        <span className="block truncate text-xs text-zinc-400">
                          {f.location || 'No location'} · {f.inspection_count} inspection{f.inspection_count === 1 ? '' : 's'}
                          {f.last_inspection ? ` · ${MODE_LABEL[f.last_inspection.mode]}` : ''}
                        </span>
                      </span>
                      <span className="icon-btn shrink-0 group-hover:border-lime-400 group-hover:bg-lime-400 group-hover:text-ink-950">
                        <ArrowIcon />
                      </span>
                    </Link>
                  </li>
                )
              })}
            </ul>
          )}
        </Card>
      </div>
      {open && <PanelDrawer panelId={open} onClose={() => setOpen(null)} onChanged={reload} />}
    </div>
  )
}
