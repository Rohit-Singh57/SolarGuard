import { Link, useNavigate, useParams } from 'react-router-dom'
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import api, { errorText } from '../api/client'
import { Button, Card, Empty, ErrorBox, LEVELS, LEVEL_COLOR, Loading, MODE_LABEL, cap, fmtDate, useLoad } from '../ui'

const STATUS_STYLE = { done: 'text-emerald-400', failed: 'text-rose-400', processing: 'text-green-300', queued: 'text-zinc-400' }

export default function Farm() {
  const { farmId } = useParams()
  const navigate = useNavigate()
  const { data, error, loading, reload } = useLoad(
    () =>
      Promise.all([api.get(`/farms/${farmId}`), api.get(`/farms/${farmId}/inspections`), api.get(`/farms/${farmId}/history`)]).then(
        ([f, i, h]) => ({ farm: f.data, inspections: i.data, history: h.data.inspections }),
      ),
    [farmId],
  )
  if (loading) return <Loading />
  if (error) return <ErrorBox>{errorText(error)}</ErrorBox>
  const { farm, inspections, history } = data

  const chart = history.map((h) => ({
    name: new Date(h.date).toLocaleDateString(undefined, { day: 'numeric', month: 'short' }) + ` #${h.id}`,
    ...Object.fromEntries(LEVELS.map((l) => [l, h.level_counts[l] ?? 0])),
  }))
  const removeFarm = async () => {
    if (!window.confirm(`Delete "${farm.name}" and all its inspections? This cannot be undone.`)) return
    await api.delete(`/farms/${farmId}`)
    navigate('/')
  }
  const removeInspection = async (id) => {
    if (!window.confirm(`Delete inspection #${id}? This cannot be undone.`)) return
    await api.delete(`/inspections/${id}`)
    reload()
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <p className="text-sm text-zinc-400">
            <Link to="/" className="hover:underline">
              Farms
            </Link>{' '}
            /
          </p>
          <h1 className="font-display text-3xl font-bold tracking-tight text-white">{farm.name}</h1>
          <p className="text-sm text-zinc-400">
            {farm.location || 'No location'} · {farm.panel_type}-cell panels
          </p>
        </div>
        <div className="flex flex-wrap gap-2">
          {history.length >= 2 && (
            <Link to={`/farms/${farmId}/compare`}>
              <Button variant="secondary">Compare inspections</Button>
            </Link>
          )}
          <Link to={`/farms/${farmId}/new`}>
            <Button>New inspection</Button>
          </Link>
        </div>
      </div>

      {chart.length > 0 && (
        <Card title="Panels per severity level, by inspection">
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={chart}>
                <CartesianGrid strokeDasharray="3 3" vertical={false} />
                <XAxis dataKey="name" fontSize={12} />
                <YAxis allowDecimals={false} fontSize={12} />
                <Tooltip cursor={{ fill: 'rgba(255,255,255,0.05)' }} />
                <Legend formatter={cap} />
                {LEVELS.map((l) => (
                  <Bar key={l} dataKey={l} stackId="a" fill={LEVEL_COLOR[l]} name={l} maxBarSize={56} />
                ))}
              </BarChart>
            </ResponsiveContainer>
          </div>
        </Card>
      )}

      <Card title="Inspections">
        {inspections.length === 0 ? (
          <Empty>No inspections yet. Start with “New inspection”.</Empty>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-white/10 text-zinc-400">
                <tr>
                  <th className="py-2 pr-3 font-medium">#</th>
                  <th className="py-2 pr-3 font-medium">Date</th>
                  <th className="py-2 pr-3 font-medium">Mode</th>
                  <th className="py-2 pr-3 font-medium">Status</th>
                  <th className="py-2 pr-3 font-medium">Panels</th>
                  <th className="py-2 pr-3 font-medium">Healthy</th>
                  <th className="py-2" />
                </tr>
              </thead>
              <tbody>
                {inspections.map((i) => (
                  <tr key={i.id} className="border-b border-white/[0.06]">
                    <td className="py-2 pr-3">{i.id}</td>
                    <td className="py-2 pr-3 whitespace-nowrap">{fmtDate(i.created_at)}</td>
                    <td className="py-2 pr-3 whitespace-nowrap">{MODE_LABEL[i.mode]}</td>
                    <td className={`py-2 pr-3 font-medium ${STATUS_STYLE[i.status]}`}>
                      {i.status === 'failed' ? `Rejected: ${i.error}` : cap(i.status)}
                    </td>
                    <td className="py-2 pr-3">{i.total_panels ?? '–'}</td>
                    <td className="py-2 pr-3">{i.health_score == null ? '–' : `${i.health_score.toFixed(1)}%`}</td>
                    <td className="py-2 text-right whitespace-nowrap">
                      {i.status !== 'failed' && (
                        <Link to={`/inspections/${i.id}`} className="mr-3 font-medium text-green-300 hover:underline">
                          Open
                        </Link>
                      )}
                      {(i.status === 'done' || i.status === 'failed') && (
                        <button type="button" onClick={() => removeInspection(i.id)} className="text-zinc-400 hover:text-rose-400">
                          Delete
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </Card>

      <div className="text-right">
        <Button variant="danger" onClick={removeFarm}>
          Delete farm
        </Button>
      </div>
    </div>
  )
}
