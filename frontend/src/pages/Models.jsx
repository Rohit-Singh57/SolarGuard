import api, { errorText } from '../api/client'
import { CLASS_LABEL, Card, ErrorBox, Loading, useLoad } from '../ui'

const ROWS = [
  ['rgb', 'RGB model', 'RGB image'],
  ['thermal', 'Thermal model', 'Thermal image'],
  ['fusion', 'Fusion model', 'Both images'],
  ['fusion_rgb', 'Fusion model', 'RGB image only'],
  ['fusion_thermal', 'Fusion model', 'Thermal image only'],
]
const CLASSES = ['normal', 'hotspot', 'shading', 'soiled']
const th = 'py-2 pr-3 font-medium'
const td = 'py-2 pr-3 tabular-nums'

export default function Models() {
  const { data: m, error, loading } = useLoad(() => api.get('/models/metrics').then((r) => r.data))
  if (loading) return <Loading />
  if (error) return <ErrorBox>{errorText(error)}</ErrorBox>
  const whole = m.whole_scene_test.models
  const test = m.whole_scene_test.splits?.test

  return (
    <div className="space-y-6">
      <div>
        <h1 className="font-display text-3xl font-bold tracking-tight text-white">Models</h1>
        <p className="text-sm text-zinc-300/80">
          Three models classify each panel into five health classes: {m.classes.map((c) => CLASS_LABEL[c]).join(', ')}. A panel is reported as Unknown when the model is not confident or the panel looks unlike its training data.
        </p>
      </div>

      <Card title="Whole-scene test: RGB vs thermal vs fusion">
        {test && (
          <p className="mb-3 text-sm text-zinc-300/80">
            {test.scenes} test scenes, {test.panels.toLocaleString()} panels found and cropped by the pipeline itself. Class columns show recall: the share of panels of that class that were found.
          </p>
        )}
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-white/10 text-zinc-400">
              <tr>
                <th className={th}>Model</th>
                <th className={th}>Input</th>
                <th className={th}>Accuracy</th>
                <th className={th}>Macro-F1</th>
                {CLASSES.map((c) => (
                  <th key={c} className={th}>
                    {CLASS_LABEL[c]}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {ROWS.filter(([k]) => whole[k]).map(([k, name, input]) => (
                <tr key={k} className={`border-b border-white/[0.06] ${k === 'fusion' ? 'bg-lime-400/[0.07] font-semibold text-lime-100' : ''}`}>
                  <td className="py-2 pr-3">{name}</td>
                  <td className="py-2 pr-3">{input}</td>
                  <td className={td}>{whole[k].accuracy_pct.toFixed(1)}%</td>
                  <td className={td}>{whole[k].macro_f1.toFixed(2)}</td>
                  {CLASSES.map((c) => (
                    <td key={c} className={td}>
                      {whole[k].recall_pct[c] == null ? '–' : `${whole[k].recall_pct[c].toFixed(1)}%`}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="mt-3 text-sm text-zinc-300/80">
          Hotspots cannot be seen in an ordinary photo, so the RGB model finds none of them; the thermal model is weak on soiling. Fusion covers both.
        </p>
      </Card>

      <div className="grid gap-4 md:grid-cols-2">
        <Card title="Unknown check (whole-scene test)">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-white/10 text-zinc-400">
              <tr>
                <th className={th}>Model</th>
                <th className={th}>Known panels flagged</th>
                <th className={th}>Held-out condition caught</th>
              </tr>
            </thead>
            <tbody>
              {ROWS.slice(0, 3).filter(([k]) => whole[k]?.unknown_check?.fitted_on_pipeline_val_panels).map(([k, name]) => {
                const u = whole[k].unknown_check.fitted_on_pipeline_val_panels
                return (
                  <tr key={k} className="border-b border-white/[0.06]">
                    <td className="py-2 pr-3">{name}</td>
                    <td className={td}>{u.known_flagged_unknown_pct.toFixed(1)}%</td>
                    <td className={td}>
                      {u.held_out_detected_pct.toFixed(0)}% of {u.held_out_n}
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
          <p className="mt-3 text-sm text-zinc-300/80">The held-out condition is sunlight reflection, which the models never trained on.</p>
        </Card>
        <Card title="Panel detectors (held-out test images)">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-white/10 text-zinc-400">
              <tr>
                <th className={th}>Detector</th>
                <th className={th}>Finds</th>
                <th className={th}>Precision</th>
                <th className={th}>Recall</th>
              </tr>
            </thead>
            <tbody>
              {['rgb', 'thermal'].filter((k) => m.detectors[k]).map((k) => {
                const d = m.detectors[k].test.mask ?? m.detectors[k].test.box
                return (
                  <tr key={k} className="border-b border-white/[0.06]">
                    <td className="py-2 pr-3">{k === 'rgb' ? 'RGB' : 'Thermal'}</td>
                    <td className="py-2 pr-3">{k === 'rgb' ? 'Panel arrays' : 'Single panels'}</td>
                    <td className={td}>{(d.precision * 100).toFixed(1)}%</td>
                    <td className={td}>{(d.recall * 100).toFixed(1)}%</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </Card>
      </div>

      <Card title="Models in use">
        <dl className="grid gap-x-6 gap-y-1 text-sm sm:grid-cols-2">
          {Object.entries(m.in_use).map(([k, v]) => (
            <div key={k} className="flex justify-between border-b border-white/[0.06] py-1.5">
              <dt className="text-zinc-400">{k}</dt>
              <dd className="font-mono text-xs">{v}</dd>
            </div>
          ))}
        </dl>
      </Card>

      <Card title="Limits">
        <ul className="list-disc space-y-1 pl-5 text-sm text-zinc-300">
          {m.limitations.map((l) => (
            <li key={l}>{l}</li>
          ))}
        </ul>
      </Card>
    </div>
  )
}
