import { useEffect, useState } from 'react'
import { createPortal } from 'react-dom'
import { CartesianGrid, Line, LineChart, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import api, { errorText } from '../api/client'
import { Button, CLASS_COLOR, CLASS_LABEL, ClassTag, ErrorBox, LEVEL_COLOR, LevelBadge, Loading, TREND_LABEL, cap, fmtDate, inputClass, pct, useLoad } from '../ui'

const FAULT_CLASSES = ['normal', 'soiled', 'physical_damage', 'hotspot', 'shading']

function Pic({ src, label }) {
  if (!src) return null
  return (
    <figure>
      <a href={src} target="_blank" rel="noreferrer">
        <img src={src} alt={label} className="aspect-square w-full rounded-xl border border-white/10 object-cover transition hover:border-lime-300/50" />
      </a>
      <figcaption className="mt-1 text-center text-xs text-zinc-400">{label}</figcaption>
    </figure>
  )
}

/** Severity of the panel at this grid position in every inspection of the farm (oldest first). */
function History({ panelId }) {
  const { data, loading } = useLoad(() => api.get(`/panels/${panelId}/history`).then((r) => r.data), [panelId])
  if (loading || !data) return null
  const rows = data.map((h, i) => ({ ...h, n: i + 1, label: `#${h.inspection_id}`, score: h.severity_level === 'unknown' ? null : h.severity_score }))
  return (
    <div>
      <h3 className="mb-1 text-sm font-semibold">History of this position</h3>
      {rows.length < 2 ? (
        <p className="text-sm text-zinc-400">First inspection of this position. The chart appears after the next inspection of this farm.</p>
      ) : (
        <>
          <div className="h-44">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rows} margin={{ top: 8, right: 12, left: -22, bottom: 0 }}>
                {/* severity bands (ml/configs/pipeline.yaml severity.levels): low <= 25, medium <= 50, high <= 75, critical */}
                <ReferenceArea y1={0} y2={25} fill="#eab308" fillOpacity={0.04} />
                <ReferenceArea y1={25} y2={50} fill="#f97316" fillOpacity={0.05} />
                <ReferenceArea y1={50} y2={75} fill="#dc2626" fillOpacity={0.06} />
                <ReferenceArea y1={75} y2={100} fill="#7e22ce" fillOpacity={0.08} />
                <CartesianGrid vertical={false} />
                <XAxis dataKey="label" tickLine={false} axisLine={false} fontSize={11} />
                <YAxis domain={[0, 100]} ticks={[0, 25, 50, 75, 100]} tickLine={false} axisLine={false} fontSize={11} />
                <Tooltip
                  cursor={{ stroke: 'rgba(255,255,255,0.15)' }}
                  formatter={(v, _, item) => [v == null ? 'Unknown' : `${v.toFixed(0)} (${cap(item.payload.severity_level)})`, 'Severity']}
                  labelFormatter={(_, pl) => (pl?.[0] ? `${fmtDate(pl[0].payload.date)} · ${CLASS_LABEL[pl[0].payload.predicted_class]}` : '')}
                />
                <Line
                  type="monotone"
                  dataKey="score"
                  stroke="#d9ef2b"
                  strokeWidth={2}
                  connectNulls
                  isAnimationActive={false}
                  dot={({ cx, cy, payload }) =>
                    cx == null || cy == null ? null : (
                      <circle key={payload.n} cx={cx} cy={cy} r={payload.is_current ? 6 : 4} fill={LEVEL_COLOR[payload.severity_level]}
                        stroke={payload.is_current ? '#fff' : 'none'} strokeWidth={2} />
                    )
                  }
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
          <p className="mt-1 text-xs text-zinc-400">
            Severity 0-100 in each inspection of this farm (white ring = this inspection). Panels are matched by row and column, so
            this only holds when the inspections show the same view.
          </p>
        </>
      )}
    </div>
  )
}

function Task({ panel, onChange }) {
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)
  const set = async (status) => {
    setBusy(true)
    setError(null)
    try {
      await api.patch(`/panels/${panel.id}/task`, { status })
      onChange()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }
  return (
    <div>
      <h3 className="mb-1.5 text-sm font-semibold">Maintenance status</h3>
      <div className="flex gap-2" role="radiogroup" aria-label="Maintenance status">
        {['open', 'scheduled', 'resolved'].map((s) => (
          <button
            key={s}
            type="button"
            role="radio"
            aria-checked={panel.task?.status === s}
            disabled={busy}
            onClick={() => set(s)}
            className={`rounded-lg border px-3 py-1.5 text-sm capitalize ${panel.task?.status === s ? 'border-lime-400/60 bg-lime-400/15 font-medium text-lime-200' : 'border-white/15 hover:border-lime-300/50'}`}
          >
            {s}
          </button>
        ))}
      </div>
      <ErrorBox>{error}</ErrorBox>
    </div>
  )
}

function Feedback({ panel, onChange }) {
  const [open, setOpen] = useState(false)
  const [choice, setChoice] = useState('')
  const [comment, setComment] = useState('')
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)
  const send = async () => {
    setBusy(true)
    setError(null)
    try {
      const body = choice === 'not_a_panel' ? { not_a_panel: true, comment } : { corrected_class: choice, comment }
      await api.post(`/panels/${panel.id}/feedback`, body)
      setOpen(false)
      setChoice('')
      setComment('')
      onChange()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusy(false)
    }
  }
  return (
    <div>
      <h3 className="mb-1.5 text-sm font-semibold">Feedback</h3>
      {panel.feedback.map((f) => (
        <p key={f.id} className="mb-1 text-sm text-zinc-300/80">
          Reported as {f.not_a_panel ? 'not a panel' : CLASS_LABEL[f.corrected_class]} — {f.status}
          {f.comment ? ` (“${f.comment}”)` : ''}
        </p>
      ))}
      {!open ? (
        <Button variant="secondary" onClick={() => setOpen(true)}>
          Report wrong prediction
        </Button>
      ) : (
        <div className="space-y-2 rounded-lg border border-white/10 p-3">
          <select className={inputClass} value={choice} onChange={(e) => setChoice(e.target.value)} aria-label="Correct class">
            <option value="">Choose the correct class…</option>
            {FAULT_CLASSES.filter((c) => c !== panel.predicted_class).map((c) => (
              <option key={c} value={c}>
                {CLASS_LABEL[c]}
              </option>
            ))}
            <option value="not_a_panel">Not a panel</option>
          </select>
          <textarea className={inputClass} rows={2} placeholder="Comment (optional)" value={comment} onChange={(e) => setComment(e.target.value)} />
          <ErrorBox>{error}</ErrorBox>
          <div className="flex gap-2">
            <Button onClick={send} disabled={!choice || busy}>
              Send
            </Button>
            <Button variant="secondary" onClick={() => setOpen(false)}>
              Cancel
            </Button>
          </div>
          <p className="text-xs text-zinc-400">The model’s result is kept; your correction is stored next to it for review.</p>
        </div>
      )}
    </div>
  )
}

function unknownWhy(reason) {
  const r = reason ?? ''
  const parts = []
  if (r.includes('unlike'))
    parts.push('this panel looks different from the images the model was trained on (for example another camera, colour palette or viewing angle), so a high score can still be wrong')
  if (r.includes('low confidence')) parts.push('the model was not sure between several classes')
  if (r.includes('resolution too low'))
    parts.push('the thermal image is very small (under 256 pixels on its short side, like a thumbnail), so a hot spot would be only a few blurred pixels; upload the original camera image')
  return parts.length ? parts.join('; and ') + '.' : 'the result did not pass the reliability check.'
}

export default function PanelDrawer({ panelId, onClose, onChanged }) {
  const { data: p, error, loading, reload } = useLoad(() => api.get(`/panels/${panelId}`).then((r) => r.data), [panelId])
  useEffect(() => {
    const esc = (e) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', esc)
    return () => window.removeEventListener('keydown', esc)
  }, [onClose])
  const changed = () => {
    reload()
    onChanged?.()
  }
  const probs = p ? Object.entries(p.probabilities).sort((a, b) => b[1] - a[1]) : []

  // rendered into <body>: the page's entry animation (a transform) would otherwise keep the drawer
  // under the sticky header
  return createPortal(
    <div className="animate-fade fixed inset-0 z-40 flex justify-end bg-ink-950/60 backdrop-blur-sm" onClick={onClose}>
      <aside
        role="dialog"
        aria-modal="true"
        aria-label="Panel details"
        className="glass-strong h-full w-full max-w-xl overflow-y-auto p-6 [animation:rise_.45s_cubic-bezier(.22,1,.36,1)_both]"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="mb-4 flex items-start justify-between gap-3">
          <div>
            <h2 className="text-xl font-bold">{p ? `Panel ${p.panel_code}` : 'Panel'}</h2>
            {p && (
              <p className="text-sm text-zinc-400">
                Row {p.grid_row}, column {p.grid_col}
                {p.grid_estimated === false && ' · covers several panels (grid lines not found)'}
              </p>
            )}
          </div>
          <Button variant="secondary" onClick={onClose}>
            Close
          </Button>
        </div>
        {loading && !p && <Loading />}
        {error && <ErrorBox>{errorText(error)}</ErrorBox>}
        {p && (
          <div className="space-y-5">
            <div className="flex flex-wrap items-center gap-x-4 gap-y-2 rounded-lg bg-white/[0.04] p-3">
              <span className="text-lg font-semibold">
                <ClassTag value={p.predicted_class} />
              </span>
              <LevelBadge level={p.severity_level} />
              {!p.is_unknown && <span className="text-sm text-zinc-300/80">Confidence {pct(p.confidence)}</span>}
              {!p.is_unknown && p.predicted_class !== 'normal' && (
                <span className="text-sm text-zinc-300/80">
                  Severity {p.severity_score.toFixed(0)} · Priority {p.priority_score.toFixed(0)}
                  {p.trend ? ` · ${TREND_LABEL[p.trend]}` : ''}
                </span>
              )}
            </div>
            {p.is_unknown && (
              <div className="space-y-1.5 rounded-lg border border-white/15 bg-white/[0.04] p-3 text-sm text-zinc-300">
                <p>
                  <b>Result: Unknown.</b> The model's raw guess was {CLASS_LABEL[p.model_class]} ({pct(p.confidence)}), but the
                  system does not trust it, so the panel is not counted as {CLASS_LABEL[p.model_class]}.
                </p>
                <p>Why: {unknownWhy(p.unknown_reason)}</p>
                <p>Please inspect this panel manually.</p>
              </div>
            )}
            <p className="text-sm">
              <b>Recommended action:</b> {p.recommendation}
            </p>

            <div className="grid grid-cols-3 gap-3">
              <Pic src={p.images.crop_rgb} label="RGB crop" />
              <Pic src={p.images.gradcam_rgb} label="RGB heatmap" />
              <Pic src={p.images.cells} label="Affected cells" />
              <Pic src={p.images.crop_thermal} label="Thermal crop" />
              <Pic src={p.images.gradcam_thermal} label="Thermal heatmap" />
            </div>
            <p className="text-xs text-zinc-400">Heatmaps show where the model looked (red = most important). The cell grid is a 6 × 10 guide for locating the area, not detected cells.</p>

            <div>
              <h3 className="mb-1.5 text-sm font-semibold">
                {p.is_unknown ? "Model's raw scores (not trusted for this panel)" : 'Class probabilities'}
              </h3>
              <ul className="space-y-1.5">
                {probs.map(([c, v]) => (
                  <li key={c} className="grid grid-cols-[9rem_1fr_3rem] items-center gap-2 text-sm">
                    <span>{CLASS_LABEL[c]}</span>
                    <span className="h-2.5 overflow-hidden rounded-full bg-white/[0.06]">
                      <span className="block h-full rounded-full" style={{ width: `${v * 100}%`, background: p.is_unknown ? '#9ca3af' : CLASS_COLOR[c] }} />
                    </span>
                    <span className="text-right tabular-nums text-zinc-300/80">{pct(v)}</span>
                  </li>
                ))}
              </ul>
            </div>

            <History panelId={p.id} />

            <dl className="grid grid-cols-2 gap-x-4 gap-y-2 text-sm">
              {p.fusion_alpha && (
                <>
                  <dt className="text-zinc-400">Model relied on</dt>
                  <dd>
                    RGB {pct(p.fusion_alpha.rgb)} · Thermal {pct(p.fusion_alpha.thermal)}
                  </dd>
                </>
              )}
              <dt className="text-zinc-400">Affected area</dt>
              <dd>{pct(p.affected_area)}</dd>
              <dt className="text-zinc-400">Affected cells</dt>
              <dd className="break-words">{p.affected_cells.length ? p.affected_cells.join(', ') : '–'}</dd>
              {p.thermal_contrast != null && (
                <>
                  <dt className="text-zinc-400">Thermal contrast</dt>
                  <dd>{p.thermal_contrast.toFixed(0)} gray levels (not a temperature)</dd>
                </>
              )}
            </dl>

            {(p.is_unknown || p.predicted_class !== 'normal') && <Task panel={p} onChange={changed} />}
            <Feedback panel={p} onChange={changed} />
          </div>
        )}
      </aside>
    </div>,
    document.body,
  )
}
