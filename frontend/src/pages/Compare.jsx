import { useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router-dom'
import api, { errorText } from '../api/client'
import FarmMap from '../components/FarmMap'
import { Card, ClassTag, Empty, ErrorBox, Loading, MODE_LABEL, Stat, fmtDate, inputClass, useLoad } from '../ui'

const CHANGE = {
  new_fault: ['New fault', '#dc2626'],
  worsened: ['Worsened', '#f97316'],
  improved: ['Improved', '#0284c7'],
  resolved: ['Resolved', '#16a34a'],
  unchanged: ['Unchanged', '#6b7280'],
}

export default function Compare() {
  const { farmId } = useParams()
  const history = useLoad(() => api.get(`/farms/${farmId}/history`).then((r) => r.data), [farmId])
  const [a, setA] = useState('')
  const [b, setB] = useState('')
  const [result, setResult] = useState(null)
  const [error, setError] = useState(null)

  const list = history.data?.inspections ?? []
  useEffect(() => {
    if (list.length >= 2 && !a && !b) {
      setA(String(list[list.length - 2].id))
      setB(String(list[list.length - 1].id))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [list.length])

  useEffect(() => {
    if (!a || !b || a === b) return setResult(null)
    let live = true
    setError(null)
    Promise.all([api.get(`/farms/${farmId}/compare`, { params: { a, b } }), api.get(`/inspections/${a}/map`), api.get(`/inspections/${b}/map`)])
      .then(([c, ma, mb]) => {
        if (!live) return
        const maps = { [ma.data.inspection_id]: ma.data, [mb.data.inspection_id]: mb.data }
        setResult({ cmp: c.data, before: maps[c.data.a], after: maps[c.data.b] })
      })
      .catch((err) => live && setError(errorText(err)))
    return () => {
      live = false
    }
  }, [a, b, farmId])

  const changed = useMemo(() => new Set(result?.cmp.changes.map((r) => `${r.grid_row},${r.grid_col}`)), [result])
  if (history.loading) return <Loading />
  if (history.error) return <ErrorBox>{errorText(history.error)}</ErrorBox>
  const option = (i) => (
    <option key={i.id} value={i.id}>
      #{i.id} · {fmtDate(i.date)} · {MODE_LABEL[i.mode]}
    </option>
  )

  return (
    <div className="space-y-6">
      <div>
        <p className="text-sm text-zinc-400">
          <Link to={`/farms/${farmId}`} className="hover:underline">
            {history.data.farm_name}
          </Link>{' '}
          /
        </p>
        <h1 className="font-display text-3xl font-bold tracking-tight text-white">Compare inspections</h1>
      </div>
      {list.length < 2 ? (
        <Empty>At least two finished inspections are needed to compare.</Empty>
      ) : (
        <>
          <Card>
            <div className="grid gap-3 sm:grid-cols-2">
              <label className="text-sm">
                <span className="mb-1 block font-medium text-zinc-300">First inspection</span>
                <select className={inputClass} value={a} onChange={(e) => setA(e.target.value)}>
                  {list.map(option)}
                </select>
              </label>
              <label className="text-sm">
                <span className="mb-1 block font-medium text-zinc-300">Second inspection</span>
                <select className={inputClass} value={b} onChange={(e) => setB(e.target.value)}>
                  {list.map(option)}
                </select>
              </label>
            </div>
            {a === b && <p className="mt-2 text-sm text-zinc-300/80">Choose two different inspections.</p>}
          </Card>
          <ErrorBox>{error}</ErrorBox>
          {result && (
            <>
              {result.cmp.warning && <ErrorBox>{result.cmp.warning} Only {Math.round(result.cmp.layout_overlap * 100)}% of panel positions match.</ErrorBox>}
              <div className="grid grid-cols-2 gap-4 md:grid-cols-5">
                {Object.entries(CHANGE).map(([k, [label, color]]) => (
                  <Stat key={k} label={label} value={result.cmp.counts[k]} color={result.cmp.counts[k] && k !== 'unchanged' ? color : undefined} />
                ))}
              </div>
              <div className="grid gap-4 md:grid-cols-2">
                <Card title={`Before · #${result.cmp.a} · ${result.cmp.health_score.before?.toFixed(1)}% healthy`}>
                  <FarmMap map={result.before} highlight={changed} />
                </Card>
                <Card title={`After · #${result.cmp.b} · ${result.cmp.health_score.after?.toFixed(1)}% healthy`}>
                  <FarmMap map={result.after} highlight={changed} />
                </Card>
              </div>
              <Card title="Changed panels">
                <p className="mb-3 text-sm text-zinc-300/80">
                  Panels are matched by row and column, so this is only meaningful when both photos show the same view. Changed panels have a white outline on the maps.
                </p>
                {result.cmp.changes.length === 0 ? (
                  <Empty>No panel changed between these two inspections.</Empty>
                ) : (
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-sm">
                      <thead className="border-b border-white/10 text-zinc-400">
                        <tr>
                          <th className="py-2 pr-3 font-medium">Row, col</th>
                          <th className="py-2 pr-3 font-medium">Change</th>
                          <th className="py-2 pr-3 font-medium">Before</th>
                          <th className="py-2 font-medium">After</th>
                        </tr>
                      </thead>
                      <tbody>
                        {result.cmp.changes.map((r) => (
                          <tr key={`${r.grid_row},${r.grid_col}`} className="border-b border-white/[0.06]">
                            <td className="py-2 pr-3">
                              {r.grid_row}, {r.grid_col}
                            </td>
                            <td className="py-2 pr-3 font-medium" style={{ color: CHANGE[r.change][1] }}>
                              {CHANGE[r.change][0]}
                            </td>
                            <td className="py-2 pr-3">
                              <ClassTag value={r.before.predicted_class} /> ({r.before.severity_score.toFixed(0)})
                            </td>
                            <td className="py-2">
                              <ClassTag value={r.after.predicted_class} /> ({r.after.severity_score.toFixed(0)})
                            </td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                )}
              </Card>
            </>
          )}
        </>
      )}
    </div>
  )
}
