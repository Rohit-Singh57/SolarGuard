import { useState } from 'react'
import { Navigate } from 'react-router-dom'
import api, { downloadFile, errorText } from '../api/client'
import { useAuth } from '../auth'
import UserManagement from '../components/UserManagement'
import { Button, CLASS_LABEL, Card, Empty, ErrorBox, Loading, Stat, Tabs, fmtDate, inputClass, pct, useLoad } from '../ui'

function FeedbackReview() {
  const [status, setStatus] = useState('pending')
  const [error, setError] = useState(null)
  const { data, loading, error: loadError, reload } = useLoad(
    () =>
      Promise.all([api.get('/admin/feedback', { params: status === 'all' ? {} : { status_filter: status } }), api.get('/admin/feedback/stats')]).then(
        ([f, s]) => ({ items: f.data, stats: s.data }),
      ),
    [status],
  )
  if (loading && !data) return <Loading />
  if (loadError) return <ErrorBox>{errorText(loadError)}</ErrorBox>
  const { items, stats } = data

  const review = async (id, decision) => {
    setError(null)
    try {
      await api.patch(`/admin/feedback/${id}`, { status: decision })
      reload()
    } catch (err) {
      setError(errorText(err))
    }
  }
  const label = (f) => (f.not_a_panel ? 'Not a panel' : CLASS_LABEL[f.corrected_class])

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <h2 className="text-xl font-semibold">Feedback review</h2>
        <Button variant="secondary" onClick={() => downloadFile('/admin/feedback/export', 'solarguard_feedback.zip')} disabled={!stats.by_status.approved}>
          Export approved corrections (ZIP)
        </Button>
      </div>
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <Stat label="All corrections" value={stats.total} />
        <Stat label="Pending" value={stats.by_status.pending ?? 0} />
        <Stat label="Approved" value={stats.by_status.approved ?? 0} />
        <Stat label="Rejected" value={stats.by_status.rejected ?? 0} />
      </div>

      <Card
        title="Corrections"
        action={
          <select className={`${inputClass} w-auto`} value={status} onChange={(e) => setStatus(e.target.value)} aria-label="Filter by status">
            <option value="pending">Pending</option>
            <option value="approved">Approved</option>
            <option value="rejected">Rejected</option>
            <option value="all">All</option>
          </select>
        }
      >
        <ErrorBox>{error}</ErrorBox>
        {items.length === 0 ? (
          <Empty>No corrections here.</Empty>
        ) : (
          <ul className="divide-y divide-white/[0.06]">
            {items.map((f) => (
              <li key={f.id} className="flex flex-wrap items-center gap-4 py-3">
                <div className="flex gap-2">
                  {[f.crop_rgb, f.crop_thermal].filter(Boolean).map((src) => (
                    <img key={src} src={src} alt="" className="h-20 w-20 rounded-lg border border-white/10 object-cover" />
                  ))}
                </div>
                <div className="min-w-56 flex-1 text-sm">
                  <p className="font-medium">
                    {f.farm_name} · inspection #{f.inspection_id} · panel {f.panel_code}
                  </p>
                  <p>
                    Model said <b>{CLASS_LABEL[f.predicted_class]}</b> ({pct(f.confidence)}); user says <b>{label(f)}</b>
                  </p>
                  {f.comment && <p className="text-zinc-300/80">“{f.comment}”</p>}
                  <p className="text-xs text-zinc-400">
                    {fmtDate(f.created_at)} · model {f.model_version}
                  </p>
                </div>
                {f.status === 'pending' ? (
                  <div className="flex gap-2">
                    <Button onClick={() => review(f.id, 'approved')}>Approve</Button>
                    <Button variant="secondary" onClick={() => review(f.id, 'rejected')}>
                      Reject
                    </Button>
                  </div>
                ) : (
                  <span className={`text-sm font-medium capitalize ${f.status === 'approved' ? 'text-emerald-400' : 'text-zinc-400'}`}>{f.status}</span>
                )}
              </li>
            ))}
          </ul>
        )}
      </Card>

      <div className="grid gap-4 md:grid-cols-2">
        <Card title="Approved corrections per predicted class">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-white/10 text-zinc-400">
              <tr>
                <th className="py-2 font-medium">Predicted class</th>
                <th className="py-2 font-medium">Panels</th>
                <th className="py-2 font-medium">Corrected</th>
                <th className="py-2 font-medium">Rate</th>
              </tr>
            </thead>
            <tbody>
              {Object.entries(stats.correction_rate_per_class).map(([c, v]) => (
                <tr key={c} className="border-b border-white/[0.06]">
                  <td className="py-2">{CLASS_LABEL[c]}</td>
                  <td className="py-2 tabular-nums">{v.panels}</td>
                  <td className="py-2 tabular-nums">{v.approved_corrections}</td>
                  <td className="py-2 tabular-nums">{v.rate_pct}%</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
        <Card title="Most-confused pairs (approved)">
          {stats.confused_pairs.length === 0 ? (
            <Empty>No approved corrections yet.</Empty>
          ) : (
            <ul className="text-sm">
              {stats.confused_pairs.map((p) => (
                <li key={`${p.predicted}-${p.corrected}`} className="flex justify-between border-b border-white/[0.06] py-2">
                  <span>
                    {CLASS_LABEL[p.predicted]} → {p.corrected === 'not_a_panel' ? 'Not a panel' : CLASS_LABEL[p.corrected]}
                  </span>
                  <span className="tabular-nums">{p.count}</span>
                </li>
              ))}
            </ul>
          )}
        </Card>
      </div>
    </div>
  )
}

export default function Admin() {
  const { user } = useAuth()
  const [tab, setTab] = useState('users')
  if (user.role !== 'admin') return <Navigate to="/" replace />
  const tabs = [
    ['users', 'Users'],
    ['feedback', 'Feedback review'],
  ]
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h1 className="font-display text-3xl font-bold tracking-tight text-white">Administration</h1>
          <p className="mt-1 text-sm text-zinc-400">Accounts, roles and the corrections users send in.</p>
        </div>
        <Tabs label="Admin sections" tabs={tabs} value={tab} onChange={setTab} />
      </div>
      {tab === 'users' ? <UserManagement /> : <FeedbackReview />}
    </div>
  )
}
