import { BrowserRouter, Link, NavLink, Navigate, Outlet, Route, Routes, useLocation } from 'react-router-dom'
import { AuthProvider, useAuth } from './auth'
import { Backdrop, Emblem, PHOTO_CREDIT, Wordmark } from './components/Brand'
import Intro from './components/Intro'
import Admin from './pages/Admin'
import Compare from './pages/Compare'
import Dashboard from './pages/Dashboard'
import Farm from './pages/Farm'
import Inspection from './pages/Inspection'
import Login from './pages/Login'
import Models from './pages/Models'
import NewInspection from './pages/NewInspection'
import { Loading } from './ui'

function Layout() {
  const { user, ready, logout } = useAuth()
  const location = useLocation()
  if (!ready) return <Loading />
  if (!user) return <Navigate to="/login" replace />
  const link = ({ isActive }) =>
    `whitespace-nowrap rounded-full px-4 py-2 text-sm font-medium transition-all duration-200 ${
      isActive ? 'bg-ink-950 text-white shadow-[inset_0_0_0_1px_rgba(255,255,255,0.08),0_8px_20px_-10px_rgba(0,0,0,0.9)]' : 'text-zinc-300 hover:bg-white/[0.06] hover:text-white'
    }`
  const initials = user.name
    .split(/\s+/)
    .map((w) => w[0])
    .join('')
    .slice(0, 2)
    .toUpperCase()
  return (
    <div className="min-h-screen text-zinc-200">
      <header className="sticky top-0 z-20 px-3 pt-3 sm:px-5">
        <div className="glass mx-auto flex max-w-7xl flex-wrap items-center gap-x-4 gap-y-2 rounded-[28px] px-4 py-3 sm:px-5">
          <Link to="/" className="flex items-center gap-2" aria-label="SolarGuard home">
            <Emblem className="h-8 w-8" />
            <Wordmark className="text-xl" />
          </Link>
          <nav className="order-3 -mx-1 flex w-full justify-center gap-1 overflow-x-auto rounded-full bg-white/[0.03] p-1 md:order-none md:mx-auto md:w-auto" aria-label="Main">
            <NavLink to="/" end className={link}>
              Dashboard
            </NavLink>
            <NavLink to="/models" className={link}>
              Models
            </NavLink>
            {user.role === 'admin' && (
              <NavLink to="/admin" className={link}>
                Admin
              </NavLink>
            )}
          </nav>
          <div className="ml-auto flex items-center gap-2 md:ml-0">
            <span className="hidden text-right lg:block">
              <span className="block text-sm font-semibold leading-tight text-white">{user.name}</span>
              <span className="block text-xs text-zinc-400">{user.role === 'admin' ? 'Administrator' : 'Inspector'}</span>
            </span>
            <span
              className={`grid h-10 w-10 place-items-center rounded-full text-sm font-bold ring-2 ring-white/10 ${
                user.role === 'admin' ? 'bg-lime-400 text-ink-950' : 'bg-zinc-100 text-ink-950'
              }`}
              title={`${user.name} (${user.role === 'admin' ? 'Administrator' : 'Inspector'})`}
              aria-hidden="true"
            >
              {initials}
            </span>
            <button type="button" onClick={logout} className="icon-btn h-10 w-10" aria-label="Sign out" title="Sign out">
              <svg viewBox="0 0 20 20" className="h-[18px] w-[18px]" fill="none" stroke="currentColor" strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                <path d="M8 4H5a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h3M13 14l4-4-4-4M17 10H8" />
              </svg>
            </button>
          </div>
        </div>
      </header>
      <main key={location.pathname} className="animate-rise mx-auto max-w-7xl px-3 py-6 sm:px-5 sm:py-8">
        <Outlet />
      </main>
      <footer className="mx-auto max-w-7xl px-4 pb-8 text-center text-xs text-zinc-500">
        SolarGuard · AI solar farm health inspection with RGB, thermal and fusion deep learning
        <span className="mt-1 block text-zinc-600">{PHOTO_CREDIT}</span>
      </footer>
    </div>
  )
}

export default function App() {
  return (
    <AuthProvider>
      <Backdrop />
      <Intro />
      <BrowserRouter>
        <Routes>
          <Route path="/login" element={<Login />} />
          <Route element={<Layout />}>
            <Route index element={<Dashboard />} />
            <Route path="farms/:farmId" element={<Farm />} />
            <Route path="farms/:farmId/new" element={<NewInspection />} />
            <Route path="farms/:farmId/compare" element={<Compare />} />
            <Route path="inspections/:inspectionId" element={<Inspection />} />
            <Route path="models" element={<Models />} />
            <Route path="admin" element={<Admin />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </BrowserRouter>
    </AuthProvider>
  )
}
