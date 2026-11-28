import { useEffect, useState } from 'react'
import { useDropzone } from 'react-dropzone'
import { Link, useNavigate, useParams } from 'react-router-dom'
import api, { errorText } from '../api/client'
import scanSrc from '../assets/media/scan.webp'
import { Photo } from '../components/Brand'
import { Button, ErrorBox, useLoad } from '../ui'

const MODES = [
  {
    id: 'rgb',
    title: 'RGB only',
    text: 'One ordinary colour photo.',
    needs: ['rgb'],
  },
  {
    id: 'thermal',
    title: 'Thermal only',
    text: 'One thermal photo.',
    needs: ['thermal'],
  },
  {
    id: 'fusion',
    title: 'RGB + thermal',
    text: 'Both photos of the same frame.',
    needs: ['rgb', 'thermal'],
    best: true,
  },
]
const ACCEPT = { 'image/jpeg': ['.jpg', '.jpeg'], 'image/png': ['.png'], 'image/tiff': ['.tif', '.tiff'] }
const MAX_MB = 25
// stages reported by the pipeline while it runs (ml/pipeline/run_pipeline.py)
const STAGES = [
  ['validating', 'Checking the images'],
  ['preprocessing', 'Preparing'],
  ['detecting', 'Finding panels'],
  ['classifying', 'Classifying each panel'],
  ['scoring', 'Severity and priority'],
  ['rendering', 'Heatmaps and map'],
]
const GAINS = ['Every panel located and numbered', 'Fault class, confidence and severity', 'Grad-CAM heatmap for each panel', 'Repair priority list and PDF report']

/* ---- icons ---------------------------------------------------------------------------------- */
const stroke = { fill: 'none', stroke: 'currentColor', strokeWidth: 1.6, strokeLinecap: 'round', strokeLinejoin: 'round' }
function ModeIcon({ id, className = 'h-6 w-6' }) {
  if (id === 'rgb')
    return (
      <svg viewBox="0 0 24 24" className={className} {...stroke} aria-hidden="true">
        <path d="M4 8h3l1.5-2h7L17 8h3v11H4z" />
        <circle cx="12" cy="13.5" r="3.5" />
      </svg>
    )
  if (id === 'thermal')
    return (
      <svg viewBox="0 0 24 24" className={className} {...stroke} aria-hidden="true">
        <path d="M10 4.5a2 2 0 0 1 4 0v9.3a4 4 0 1 1-4 0z" />
        <path d="M12 10v6" />
      </svg>
    )
  return (
    <svg viewBox="0 0 24 24" className={className} {...stroke} aria-hidden="true">
      <path d="M12 3 3 8l9 5 9-5z" />
      <path d="m3 13 9 5 9-5" />
    </svg>
  )
}
const Check = ({ className = 'h-3.5 w-3.5' }) => (
  <svg viewBox="0 0 16 16" className={className} fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d="m3.5 8.5 3 3 6-7" />
  </svg>
)

/* ---- upload panel --------------------------------------------------------------------------- */
function Drop({ kind, file, onFile, disabled }) {
  const label = kind === 'rgb' ? 'RGB image' : 'Thermal image'
  const [problem, setProblem] = useState(null)
  const [preview, setPreview] = useState(null)
  useEffect(() => {
    if (!file || /\.tiff?$/i.test(file.name)) return setPreview(null) // browsers cannot show TIFF
    const url = URL.createObjectURL(file)
    setPreview(url)
    return () => URL.revokeObjectURL(url)
  }, [file])
  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    accept: ACCEPT,
    multiple: false,
    disabled,
    noClick: !!file,
    maxSize: MAX_MB * 1024 * 1024,
    onDropAccepted: ([f]) => {
      setProblem(null)
      onFile(f)
    },
    onDropRejected: ([r]) =>
      setProblem(r.errors[0]?.code === 'file-too-large' ? `File too large (limit ${MAX_MB} MB).` : 'Unsupported format. Use JPG, PNG or TIFF.'),
  })
  return (
    <div>
      <div
        {...getRootProps()}
        className={`group relative flex aspect-[4/3] cursor-pointer flex-col overflow-hidden rounded-[22px] border text-center transition-all duration-300 ${
          isDragActive
            ? 'scale-[1.01] border-lime-400 bg-lime-400/10 shadow-[0_0_0_6px_rgba(217,239,43,0.08),0_20px_50px_-20px_rgba(217,239,43,0.5)]'
            : file
              ? 'border-white/10 bg-ink-900'
              : 'border-dashed border-white/15 bg-white/[0.025] hover:border-lime-400/50 hover:bg-lime-400/[0.03]'
        }`}
      >
        <input {...getInputProps()} aria-label={label} />
        {preview && (
          <>
            <img src={preview} alt={`${label} preview`} className={`absolute inset-0 h-full w-full object-cover ${kind === 'thermal' ? '' : 'saturate-[0.9]'}`} />
            <div className="absolute inset-0 bg-gradient-to-t from-black/85 via-black/10 to-black/30" />
          </>
        )}
        {/* corner badge */}
        <span className="absolute left-3 top-3 z-10 inline-flex items-center gap-1.5 rounded-full bg-black/50 px-3 py-1 text-xs font-semibold text-white backdrop-blur">
          <ModeIcon id={kind} className="h-3.5 w-3.5" />
          {kind === 'rgb' ? 'RGB' : 'Thermal'}
        </span>
        {file && (
          <span className="absolute right-3 top-3 z-10 grid h-7 w-7 place-items-center rounded-full bg-lime-400 text-ink-950">
            <Check />
          </span>
        )}

        {file ? (
          <div className="relative z-10 mt-auto flex items-end justify-between gap-3 p-4 text-left">
            <div className="min-w-0">
              {!preview && <p className="mb-1 text-xs text-zinc-400">TIFF images are not shown here, but will be analysed.</p>}
              <p className="truncate text-sm font-semibold text-white">{file.name}</p>
              <p className="text-xs text-zinc-300">{(file.size / 1024 / 1024).toFixed(1)} MB</p>
            </div>
            {!disabled && (
              <span className="flex shrink-0 gap-1.5">
                <button type="button" onClick={open} className="rounded-full bg-white/15 px-3 py-1.5 text-xs font-semibold text-white backdrop-blur transition hover:bg-white/25">
                  Replace
                </button>
                <button
                  type="button"
                  onClick={(e) => {
                    e.stopPropagation()
                    onFile(null)
                  }}
                  className="rounded-full bg-white/15 px-3 py-1.5 text-xs font-semibold text-white backdrop-blur transition hover:bg-rose-500/70"
                  aria-label={`Remove ${label}`}
                >
                  Remove
                </button>
              </span>
            )}
          </div>
        ) : (
          <div className="m-auto flex flex-col items-center px-6">
            <span className="grid h-14 w-14 place-items-center rounded-full border border-white/10 bg-white/[0.04] text-lime-300 transition-all duration-300 group-hover:-translate-y-1 group-hover:border-lime-400/50 group-hover:bg-lime-400 group-hover:text-ink-950">
              <svg viewBox="0 0 24 24" className="h-6 w-6" {...stroke} aria-hidden="true">
                <path d="M12 16V5m0 0-4 4m4-4 4 4M5 19h14" />
              </svg>
            </span>
            <p className="mt-4 text-sm font-semibold text-white">{isDragActive ? 'Drop it here' : `Drop the ${kind === 'rgb' ? 'colour' : 'thermal'} photo`}</p>
            <p className="mt-1 text-xs text-zinc-400">
              or <span className="font-semibold text-lime-300 underline-offset-2 group-hover:underline">browse</span> · JPG, PNG, TIFF up to {MAX_MB} MB
            </p>
          </div>
        )}
      </div>
      {problem && <p className="mt-2 text-sm text-rose-400">{problem}</p>}
    </div>
  )
}

/* ---- page ------------------------------------------------------------------------------------ */
export default function NewInspection() {
  const { farmId } = useParams()
  const navigate = useNavigate()
  const { data: farm } = useLoad(() => api.get(`/farms/${farmId}`).then((r) => r.data), [farmId])
  const [mode, setMode] = useState('fusion')
  const [files, setFiles] = useState({ rgb: null, thermal: null })
  const [job, setJob] = useState(null) // { id, status, progress, stage, error }
  const [error, setError] = useState(null)
  const current = MODES.find((m) => m.id === mode)
  const needs = current.needs
  const ready = needs.every((n) => files[n])
  const running = job && (job.status === 'queued' || job.status === 'processing')
  const step = running ? 3 : ready ? 3 : 2 // 1 is always done: a model is always chosen

  // Poll the job until it is done or rejected.
  useEffect(() => {
    if (!running) return
    const timer = setInterval(async () => {
      try {
        const { data } = await api.get(`/inspections/${job.id}/status`)
        setJob(data)
        if (data.status === 'done') navigate(`/inspections/${job.id}`)
      } catch (err) {
        setError(errorText(err))
        setJob(null)
      }
    }, 1000)
    return () => clearInterval(timer)
  }, [running, job?.id, navigate])

  const start = async () => {
    setError(null)
    const body = new FormData()
    body.append('farm_id', farmId)
    body.append('mode', mode)
    needs.forEach((n) => body.append(n, files[n]))
    try {
      setJob({ status: 'queued', progress: 0, stage: 'uploading' })
      const { data } = await api.post('/inspections', body)
      setJob(data)
      if (data.status === 'done') navigate(`/inspections/${data.id}`)
    } catch (err) {
      setError(errorText(err))
      setJob(null)
    }
  }

  const stageIdx = STAGES.findIndex(([s]) => s === job?.stage)
  const progress = job?.progress ?? 0

  return (
    <div className="space-y-5">
      {/* ---- header */}
      <section className="relative overflow-hidden rounded-[32px] border border-white/[0.06]">
        <Photo src={scanSrc} position="50% 40%" />
        <div className="relative flex flex-wrap items-end justify-between gap-6 p-6 sm:p-9">
          <div>
            <Link to={`/farms/${farmId}`} className="inline-flex items-center gap-1.5 rounded-full bg-black/35 px-3 py-1.5 text-xs font-medium text-zinc-200 backdrop-blur transition hover:bg-black/55">
              <span aria-hidden="true">←</span> {farm?.name ?? 'Back to farm'}
            </Link>
            <h1 className="mt-5 text-4xl font-bold leading-[1.05] tracking-tight text-white sm:text-5xl">
              New inspection
            </h1>
            <p className="mt-3 max-w-md text-zinc-300">Choose how to look at the farm, add the photos, and SolarGuard checks every panel in it.</p>
          </div>
          {/* step tracker */}
          <ol className="glass-photo flex items-center gap-1 rounded-full p-1.5 text-sm" aria-label="Steps">
            {['Model', 'Images', 'Analyse'].map((s, i) => {
              const n = i + 1
              const done = n < step || (n === 3 && running)
              const now = n === step && !running
              return (
                <li key={s} className={`flex items-center gap-2 rounded-full py-1.5 pl-1.5 pr-3.5 transition-colors ${now ? 'bg-white text-ink-950' : 'text-zinc-300'}`}>
                  <span
                    className={`grid h-6 w-6 place-items-center rounded-full text-xs font-bold ${
                      done ? 'bg-lime-400 text-ink-950' : now ? 'bg-ink-950 text-white' : 'bg-white/10 text-zinc-300'
                    }`}
                  >
                    {done ? <Check className="h-3 w-3" /> : n}
                  </span>
                  <span className="font-medium">{s}</span>
                </li>
              )
            })}
          </ol>
        </div>
      </section>

      <div className="grid items-start gap-5 lg:grid-cols-[minmax(0,1fr)_360px]">
        <div className="space-y-5">
          {/* ---- 1. model */}
          <section className="glass glass-edge animate-rise rounded-[26px] p-5 sm:p-6">
            <div className="mb-5 flex items-baseline justify-between gap-3">
              <h2 className="text-[15px] font-semibold text-white">
                <span className="mr-2 text-zinc-500">01</span>Choose the model
              </h2>
            </div>
            <div className="grid gap-3 md:grid-cols-3" role="radiogroup" aria-label="Inspection mode">
              {MODES.map((m) => {
                const on = mode === m.id
                return (
                  <button
                    key={m.id}
                    type="button"
                    role="radio"
                    aria-checked={on}
                    disabled={running}
                    onClick={() => setMode(m.id)}
                    className={`group relative flex flex-col overflow-hidden rounded-[22px] border p-4 text-left transition-all duration-300 disabled:cursor-not-allowed ${
                      on
                        ? 'border-lime-400/70 bg-gradient-to-b from-lime-400/[0.12] to-lime-400/[0.02] shadow-[0_18px_40px_-22px_rgba(217,239,43,0.55)]'
                        : 'border-white/[0.08] bg-white/[0.025] hover:-translate-y-0.5 hover:border-white/20 hover:bg-white/[0.05]'
                    }`}
                  >
                    <div className="flex items-start justify-between">
                      <span
                        className={`grid h-11 w-11 place-items-center rounded-2xl transition-colors ${on ? 'bg-lime-400 text-ink-950' : 'bg-white/[0.06] text-zinc-200 group-hover:text-white'}`}
                      >
                        <ModeIcon id={m.id} />
                      </span>
                      <span className={`grid h-5 w-5 place-items-center rounded-full border-2 transition ${on ? 'border-lime-400' : 'border-white/25'}`}>
                        <span className={`h-2 w-2 rounded-full bg-lime-400 transition-transform ${on ? 'scale-100' : 'scale-0'}`} />
                      </span>
                    </div>
                    <span className="mt-4 flex items-center gap-2">
                      <span className="font-semibold text-white">{m.title}</span>
                      {m.best && <span className="rounded-full bg-lime-400/15 px-2 py-0.5 text-[10px] font-bold uppercase tracking-wider text-lime-300">Best</span>}
                    </span>
                    <span className="mt-1 text-sm text-zinc-400">{m.text}</span>
                  </button>
                )
              })}
            </div>
          </section>

          {/* ---- 2. images */}
          <section className="glass glass-edge animate-rise rounded-[26px] p-5 sm:p-6" style={{ animationDelay: '0.08s' }}>
            <div className="mb-5 flex items-baseline justify-between gap-3">
              <h2 className="text-[15px] font-semibold text-white">
                <span className="mr-2 text-zinc-500">02</span>Upload the image{needs.length > 1 ? 's' : ''}
              </h2>
              <span className="tabular text-xs text-zinc-500">
                {needs.filter((n) => files[n]).length} of {needs.length} added
              </span>
            </div>
            <div className={`grid gap-4 ${needs.length > 1 ? 'sm:grid-cols-2' : 'sm:max-w-md'}`}>
              {needs.map((n) => (
                <Drop key={n} kind={n} file={files[n]} disabled={running} onFile={(f) => setFiles((fs) => ({ ...fs, [n]: f }))} />
              ))}
            </div>
            {mode === 'fusion' && (
              <p className="mt-4 flex items-start gap-2 rounded-2xl bg-white/[0.03] px-4 py-3 text-sm text-zinc-400">
                <span className="mt-0.5 grid h-4 w-4 shrink-0 place-items-center rounded-full bg-lime-400/15 text-[10px] font-bold text-lime-300">i</span>
                Both photos must show the same frame (same view and framing). They are not aligned automatically.
              </p>
            )}
          </section>
        </div>

        {/* ---- summary / run */}
        <aside className="glass glass-edge animate-rise rounded-[26px] p-5 sm:p-6 lg:sticky lg:top-28" style={{ animationDelay: '0.14s' }}>
          {running ? (
            <>
              <div className="flex items-baseline justify-between">
                <h2 className="text-[15px] font-semibold text-white">Analysing</h2>
                <span className="tabular text-3xl font-bold tracking-tight text-white">
                  {progress}
                  <span className="text-base text-zinc-400">%</span>
                </span>
              </div>
              <div className="mt-4 h-2 overflow-hidden rounded-full bg-white/[0.07]" role="progressbar" aria-valuenow={progress} aria-valuemin={0} aria-valuemax={100}>
                <div className="h-full rounded-full bg-lime-400 shadow-[0_0_14px_rgba(217,239,43,0.7)] transition-all duration-700" style={{ width: `${Math.max(progress, 3)}%` }} />
              </div>
              <ol className="mt-5 space-y-1">
                {STAGES.map(([s, label], i) => {
                  const done = stageIdx > i
                  const now = stageIdx === i
                  return (
                    <li key={s} className={`flex items-center gap-3 rounded-xl px-2 py-1.5 text-sm transition ${now ? 'bg-white/[0.05] text-white' : done ? 'text-zinc-300' : 'text-zinc-500'}`}>
                      <span
                        className={`grid h-5 w-5 shrink-0 place-items-center rounded-full ${
                          done ? 'bg-lime-400 text-ink-950' : now ? 'border-2 border-lime-400 border-t-transparent animate-spin' : 'border border-white/15'
                        }`}
                      >
                        {done && <Check className="h-3 w-3" />}
                      </span>
                      {label}
                    </li>
                  )
                })}
              </ol>
              {stageIdx < 0 && <p className="mt-3 text-xs text-zinc-500">{job.stage === 'waiting for GPU' ? 'Waiting for the GPU…' : 'Uploading…'}</p>}
            </>
          ) : (
            <>
              <h2 className="text-[15px] font-semibold text-white">Summary</h2>
              <dl className="mt-4 space-y-3 text-sm">
                <div className="flex justify-between gap-3">
                  <dt className="text-zinc-400">Farm</dt>
                  <dd className="truncate font-medium text-white">{farm?.name ?? '…'}</dd>
                </div>
                <div className="flex justify-between gap-3">
                  <dt className="text-zinc-400">Model</dt>
                  <dd className="flex items-center gap-1.5 font-medium text-white">
                    <ModeIcon id={mode} className="h-4 w-4 text-lime-300" />
                    {current.title}
                  </dd>
                </div>
                {needs.map((n) => (
                  <div key={n} className="flex justify-between gap-3">
                    <dt className="text-zinc-400">{n === 'rgb' ? 'RGB image' : 'Thermal image'}</dt>
                    <dd className={`flex min-w-0 items-center gap-1.5 font-medium ${files[n] ? 'text-white' : 'text-zinc-500'}`}>
                      {files[n] ? (
                        <>
                          <span className="text-lime-300">
                            <Check />
                          </span>
                          <span className="truncate">{files[n].name}</span>
                        </>
                      ) : (
                        'Missing'
                      )}
                    </dd>
                  </div>
                ))}
              </dl>

              <div className="my-5 h-px bg-white/[0.06]" />
              <p className="text-xs font-medium uppercase tracking-wider text-zinc-500">You will get</p>
              <ul className="mt-3 space-y-2.5">
                {GAINS.map((g) => (
                  <li key={g} className="flex items-start gap-2.5 text-sm text-zinc-300">
                    <span className="mt-0.5 grid h-4 w-4 shrink-0 place-items-center rounded-full bg-lime-400/15 text-lime-300">
                      <Check className="h-2.5 w-2.5" />
                    </span>
                    {g}
                  </li>
                ))}
              </ul>

              <div className="mt-6 space-y-3">
                {job?.status === 'failed' && <ErrorBox>Image rejected: {job.error}</ErrorBox>}
                <ErrorBox>{error}</ErrorBox>
                <Button onClick={start} disabled={!ready} className="flex w-full items-center justify-center gap-2 py-3.5 text-[15px]">
                  Start inspection
                  <span aria-hidden="true">→</span>
                </Button>
                {!ready && (
                  <p className="text-center text-xs text-zinc-500">
                    Add the {needs.filter((n) => !files[n]).map((n) => (n === 'rgb' ? 'RGB' : 'thermal')).join(' and ')} image to start.
                  </p>
                )}
              </div>
            </>
          )}
        </aside>
      </div>
    </div>
  )
}
