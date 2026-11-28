import { useState } from 'react'
import { Navigate } from 'react-router-dom'
import { errorText } from '../api/client'
import { useAuth } from '../auth'
import sunriseSrc from '../assets/media/sunrise.webp'
import { Emblem, PHOTO_CREDIT, Photo, Wordmark } from '../components/Brand'
import { Button, ErrorBox, Field, Tabs, inputClass } from '../ui'

const TABS = [
  { id: 'inspector', label: 'Inspector', hint: 'Upload images, inspect farms, track repairs.' },
  { id: 'admin', label: 'Administrator', hint: 'Manage users and review corrections.' },
]

const FEATURES = ['RGB · thermal · fusion', 'Five fault classes', 'Heatmaps and severity', 'PDF reports']

export default function Login() {
  const { user, login, register } = useAuth()
  const [tab, setTab] = useState('inspector')
  const [mode, setMode] = useState('login') // login | register (inspector tab only)
  const [form, setForm] = useState({ name: '', email: '', password: '' })
  const [showPw, setShowPw] = useState(false)
  const [error, setError] = useState(null)
  const [busy, setBusy] = useState(false)
  if (user) return <Navigate to={tab === 'admin' && user.role === 'admin' ? '/admin' : '/'} replace />

  const set = (k) => (e) => setForm({ ...form, [k]: e.target.value })
  const pickTab = (id) => {
    setTab(id)
    setMode('login')
    setError(null)
  }
  const submit = async (e) => {
    e.preventDefault()
    setError(null)
    setBusy(true)
    try {
      if (mode === 'login') await login(form.email, form.password, tab === 'admin')
      else await register(form.name, form.email, form.password)
    } catch (err) {
      setError(err.isAxiosError ? errorText(err) : err.message)
    } finally {
      setBusy(false)
    }
  }
  const isAdmin = tab === 'admin'

  return (
    <main className="relative min-h-screen overflow-hidden">
      <Photo src={sunriseSrc} position="50% 20%" className="fixed" />
      <div className="relative mx-auto flex min-h-screen max-w-7xl flex-col px-4 py-5 sm:px-8">
        <header className="flex items-center justify-between">
          <span className="flex items-center gap-2">
            <Emblem className="h-8 w-8" />
            <Wordmark className="text-xl" />
          </span>
          <span className="hidden rounded-full border border-white/10 bg-black/30 px-3.5 py-1.5 text-xs text-zinc-300 backdrop-blur sm:block">
            AI solar farm health inspection
          </span>
        </header>

        <div className="grid flex-1 items-center gap-10 py-10 lg:grid-cols-[1.2fr_1fr]">
          {/* ---- hero */}
          <section className="animate-rise">
            <h2 className="text-5xl font-bold leading-[1.02] tracking-tight text-white sm:text-6xl lg:text-7xl">
              Every panel.
              <br />
              Every fault.
              <br />
              <span className="text-lime-400">Explained.</span>
            </h2>
            <p className="mt-6 max-w-md text-base text-zinc-300 sm:text-lg">
              Find every solar panel in a drone, rooftop or thermal image, classify its health and see why.
            </p>
            <ul className="mt-8 flex flex-wrap gap-2">
              {FEATURES.map((f) => (
                <li key={f} className="glass-photo rounded-full px-4 py-2 text-sm text-zinc-200">
                  {f}
                </li>
              ))}
            </ul>
          </section>

          {/* ---- form */}
          <form onSubmit={submit} className="glass-photo animate-rise w-full max-w-md justify-self-center space-y-5 rounded-[30px] p-6 sm:p-8 lg:justify-self-end" style={{ animationDelay: '0.12s' }}>
            <Tabs label="Sign in as" tabs={TABS.map((t) => [t.id, t.label])} value={tab} onChange={pickTab} />

            <div>
              <h1 className="text-2xl font-bold tracking-tight text-white sm:text-3xl">
                {isAdmin ? 'Administrator sign in' : mode === 'login' ? 'Welcome back' : 'Create an account'}
              </h1>
              <p className="mt-1.5 text-sm text-zinc-400">{TABS.find((t) => t.id === tab).hint}</p>
            </div>

            {mode === 'register' && (
              <Field label="Name">
                <input className={inputClass} value={form.name} onChange={set('name')} required autoComplete="name" />
              </Field>
            )}
            <Field label="Email">
              <input className={inputClass} type="email" value={form.email} onChange={set('email')} required autoComplete="email" placeholder="you@company.com" />
            </Field>
            <Field label="Password" hint={mode === 'register' ? 'At least 8 characters.' : undefined}>
              <div className="relative">
                <input
                  className={`${inputClass} pr-16`}
                  type={showPw ? 'text' : 'password'}
                  value={form.password}
                  onChange={set('password')}
                  required
                  minLength={mode === 'register' ? 8 : undefined}
                  autoComplete={mode === 'login' ? 'current-password' : 'new-password'}
                />
                <button
                  type="button"
                  onClick={() => setShowPw(!showPw)}
                  className="absolute inset-y-0 right-4 text-xs font-semibold text-zinc-400 hover:text-lime-300"
                  aria-label={showPw ? 'Hide password' : 'Show password'}
                >
                  {showPw ? 'Hide' : 'Show'}
                </button>
              </div>
            </Field>
            <ErrorBox>{error}</ErrorBox>
            <Button type="submit" disabled={busy} className="w-full py-3">
              {busy ? 'Please wait…' : mode === 'register' ? 'Create account' : isAdmin ? 'Sign in as administrator' : 'Sign in'}
            </Button>

            {isAdmin ? (
              <p className="text-center text-xs text-zinc-500">Administrator accounts are given by an existing administrator. There is no sign-up here.</p>
            ) : (
              <p className="text-center text-sm text-zinc-400">
                {mode === 'login' ? 'No account yet?' : 'Already have an account?'}{' '}
                <button
                  type="button"
                  className="font-semibold text-lime-300 hover:text-lime-200"
                  onClick={() => {
                    setMode(mode === 'login' ? 'register' : 'login')
                    setError(null)
                  }}
                >
                  {mode === 'login' ? 'Create one' : 'Sign in'}
                </button>
              </p>
            )}
          </form>
        </div>
        <p className="text-center text-[11px] text-zinc-500">{PHOTO_CREDIT}</p>
      </div>
    </main>
  )
}
