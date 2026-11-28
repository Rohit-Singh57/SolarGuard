import { useState } from 'react'
import api, { errorText } from '../api/client'
import { useAuth } from '../auth'
import { Button, Card, ErrorBox, Loading, Stat, fmtDate, inputClass, useLoad } from '../ui'

function RoleBadge({ role }) {
  return role === 'admin' ? (
    <span className="rounded-full border border-lime-400/40 bg-lime-400/15 px-2 py-0.5 text-xs font-medium text-lime-200">Admin</span>
  ) : (
    <span className="rounded-full border border-green-400/30 bg-green-400/10 px-2 py-0.5 text-xs font-medium text-green-200">Inspector</span>
  )
}

export default function UserManagement() {
  const { user: me } = useAuth()
  const { data: users, loading, error: loadError, reload } = useLoad(() => api.get('/admin/users').then((r) => r.data), [])
  const [error, setError] = useState(null)
  const [busyId, setBusyId] = useState(null)
  const [query, setQuery] = useState('')

  if (loading && !users) return <Loading />
  if (loadError) return <ErrorBox>{errorText(loadError)}</ErrorBox>

  const change = async (u, body, question) => {
    if (question && !window.confirm(question)) return
    setError(null)
    setBusyId(u.id)
    try {
      await api.patch(`/admin/users/${u.id}`, body)
      reload()
    } catch (err) {
      setError(errorText(err))
    } finally {
      setBusyId(null)
    }
  }

  const q = query.trim().toLowerCase()
  const shown = users.filter((u) => !q || u.name.toLowerCase().includes(q) || u.email.toLowerCase().includes(q))
  const count = (f) => users.filter(f).length

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4">
        <Stat label="All accounts" value={users.length} />
        <Stat label="Inspectors" value={count((u) => u.role === 'user')} />
        <Stat label="Administrators" value={count((u) => u.role === 'admin')} />
        <Stat label="Disabled" value={count((u) => !u.is_active)} />
      </div>
      <Card
        title="Accounts"
        action={
          <input className={`${inputClass} w-56`} placeholder="Search name or email" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Search users" />
        }
      >
        <ErrorBox>{error}</ErrorBox>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-white/10 text-zinc-400">
              <tr>
                <th className="py-2 pr-3 font-medium">Name</th>
                <th className="py-2 pr-3 font-medium">Role</th>
                <th className="py-2 pr-3 font-medium">Status</th>
                <th className="py-2 pr-3 font-medium">Farms</th>
                <th className="py-2 pr-3 font-medium">Inspections</th>
                <th className="py-2 pr-3 font-medium">Joined</th>
                <th className="py-2 font-medium">Actions</th>
              </tr>
            </thead>
            <tbody>
              {shown.map((u) => {
                const self = u.id === me.id
                const busy = busyId === u.id
                return (
                  <tr key={u.id} className={`border-b border-white/[0.06] ${u.is_active ? '' : 'text-zinc-500'}`}>
                    <td className="py-2 pr-3">
                      <p className="font-medium">
                        {u.name} {self && <span className="text-xs font-normal text-zinc-400">(you)</span>}
                      </p>
                      <p className="text-xs text-zinc-400">{u.email}</p>
                    </td>
                    <td className="py-2 pr-3">
                      <RoleBadge role={u.role} />
                    </td>
                    <td className="py-2 pr-3">
                      {u.is_active ? <span className="text-emerald-400">Active</span> : <span className="font-medium text-rose-400">Disabled</span>}
                    </td>
                    <td className="py-2 pr-3 tabular-nums">{u.farms}</td>
                    <td className="py-2 pr-3 tabular-nums">{u.inspections}</td>
                    <td className="py-2 pr-3 whitespace-nowrap">{fmtDate(u.created_at)}</td>
                    <td className="py-2">
                      {self ? (
                        <span className="text-xs text-zinc-400">Cannot change your own account</span>
                      ) : (
                        <div className="flex flex-wrap gap-2">
                          {u.role === 'user' ? (
                            <Button variant="secondary" disabled={busy} onClick={() => change(u, { role: 'admin' }, `Give ${u.name} administrator access?`)}>
                              Make admin
                            </Button>
                          ) : (
                            <Button variant="secondary" disabled={busy} onClick={() => change(u, { role: 'user' }, `Remove administrator access from ${u.name}?`)}>
                              Remove admin
                            </Button>
                          )}
                          {u.is_active ? (
                            <Button
                              variant="secondary"
                              disabled={busy}
                              onClick={() => change(u, { is_active: false }, `Disable ${u.name}? They will be signed out and cannot sign in. Their farms and inspections are kept.`)}
                            >
                              Disable
                            </Button>
                          ) : (
                            <Button variant="secondary" disabled={busy} onClick={() => change(u, { is_active: true })}>
                              Enable
                            </Button>
                          )}
                        </div>
                      )}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-xs text-zinc-400">
          Disabling keeps all of the user's farms and inspections. At least one active administrator must remain.
        </p>
      </Card>
    </div>
  )
}
