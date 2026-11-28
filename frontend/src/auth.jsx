import { createContext, useContext, useEffect, useState } from 'react'
import api from './api/client'

const AuthContext = createContext(null)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  const [ready, setReady] = useState(false)

  useEffect(() => {
    if (!localStorage.getItem('token')) {
      setReady(true)
      return
    }
    api
      .get('/auth/me')
      .then((res) => setUser(res.data))
      .catch(() => localStorage.removeItem('token'))
      .finally(() => setReady(true))
  }, [])

  const accept = (data) => {
    localStorage.setItem('token', data.access_token)
    setUser(data.user)
  }
  // asAdmin: signing in on the Administrator tab. The server still checks the role on every
  // admin request; this only gives a clear message when a normal account uses that tab.
  const login = async (email, password, asAdmin = false) => {
    const form = new URLSearchParams({ username: email, password })
    const data = (await api.post('/auth/login', form)).data
    if (asAdmin && data.user.role !== 'admin') throw new Error('This account does not have administrator access. Use the Inspector tab.')
    accept(data)
    return data.user
  }
  const register = async (name, email, password) => {
    accept((await api.post('/auth/register', { name, email, password })).data)
  }
  const logout = () => {
    localStorage.removeItem('token')
    setUser(null)
  }

  return <AuthContext.Provider value={{ user, ready, login, register, logout }}>{children}</AuthContext.Provider>
}

// eslint-disable-next-line react/only-export-components
export const useAuth = () => useContext(AuthContext)
