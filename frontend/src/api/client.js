import axios from 'axios'

// All requests go to /api/v1; Vite proxies /api and /files to the FastAPI backend in development.
const api = axios.create({ baseURL: '/api/v1' })

api.interceptors.request.use((config) => {
  const token = localStorage.getItem('token')
  if (token) config.headers.Authorization = `Bearer ${token}`
  return config
})

// An expired or missing session sends the user back to the login page.
api.interceptors.response.use(
  (res) => res,
  (err) => {
    if (err.response?.status === 401 && !err.config.url.startsWith('/auth/')) {
      localStorage.removeItem('token')
      if (window.location.pathname !== '/login') window.location.assign('/login')
    }
    return Promise.reject(err)
  },
)

/** A readable message from an API error (FastAPI puts it in `detail`). */
export function errorText(err, fallback = 'Something went wrong. Please try again.') {
  const d = err?.response?.data?.detail
  if (typeof d === 'string') return d
  if (Array.isArray(d) && d.length) return d.map((x) => x.msg?.replace(/^Value error, /, '')).join(' ')
  if (!err?.response) return 'The server cannot be reached. Is the backend running?'
  return fallback
}

/** Download a file from an endpoint that needs the login token. */
export async function downloadFile(url, filename) {
  const res = await api.get(url.replace(/^\/api\/v1/, ''), { responseType: 'blob' })
  const link = document.createElement('a')
  link.href = URL.createObjectURL(res.data)
  link.download = filename
  link.click()
  URL.revokeObjectURL(link.href)
}

export default api
