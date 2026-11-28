import { useId } from 'react'
import { LEVELS, LEVEL_COLOR, cap } from '../ui'

/** The uploaded image with every panel outlined in its severity colour. Click a panel to open it.
 *  fill: the image fits inside its parent's height (the parent sets the height), no legend.
 *  show(p): "on" | "focus" (bolder) | "faint" | "off" per panel (map filters); default "on". */
export default function FarmMap({ map, selectedId, onSelect, highlight, hoverId, onHover, fill = false, show }) {
  const clip = `map-clip-${useId().replace(/[^a-zA-Z0-9_-]/g, '')}`
  if (!map?.image?.url || !map.image.width) return <p className="text-sm text-zinc-400">No image available.</p>
  const { width, height, url } = map.image
  const stroke = Math.max(width / 420, 1.5)
  const svg = (
    <svg
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="xMidYMid meet"
      className={fill ? 'h-full w-full' : 'w-full rounded-xl bg-black/60 ring-1 ring-white/10'}
      role="img"
      aria-label="Farm map with panel outlines"
    >
      {/* outlines of panels cut by the photo edge are clipped to the photo */}
      <clipPath id={clip}>
        <rect width={width} height={height} />
      </clipPath>
      <image href={url} width={width} height={height} />
      <g clipPath={`url(#${clip})`}>
      {map.panels.map((p) => {
        if (!p.quad) return null
        const state = show ? show(p) : 'on'
        if (state === 'off') return null
        const faint = state === 'faint'
        const focus = state === 'focus'
        const color = LEVEL_COLOR[p.severity_level]
        const active = p.id === selectedId || p.id === hoverId
        const marked = highlight?.has(`${p.grid_row},${p.grid_col}`)
        return (
          <polygon
            key={p.id}
            points={p.quad.map((q) => q.join(',')).join(' ')}
            fill={color}
            fillOpacity={active ? 0.5 : faint ? 0 : focus ? 0.42 : p.severity_level === 'healthy' ? 0.08 : 0.26}
            stroke={active || marked ? '#ffffff' : color}
            strokeOpacity={faint && !active ? 0.3 : 1}
            strokeWidth={active || marked ? stroke * 2 : faint ? stroke * 0.6 : focus ? stroke * 1.8 : stroke}
            strokeLinejoin="round"
            className={onSelect ? 'cursor-pointer transition-[fill-opacity] duration-150 hover:fill-opacity-60' : ''}
            onClick={onSelect ? () => onSelect(p.id) : undefined}
            onMouseEnter={onHover ? () => onHover(p.id) : undefined}
            onMouseLeave={onHover ? () => onHover(null) : undefined}
          >
            <title>{`${p.panel_code}: ${p.predicted_class.replace('_', ' ')} (${p.severity_level})`}</title>
          </polygon>
        )
      })}
      </g>
    </svg>
  )
  if (fill) return svg
  return (
    <div>
      {svg}
      <ul className="mt-2 flex flex-wrap gap-x-4 gap-y-1 text-xs text-zinc-300/80">
        {LEVELS.map((l) => (
          <li key={l} className="flex items-center gap-1.5">
            <span className="h-3 w-3 rounded-sm" style={{ background: LEVEL_COLOR[l] }} />
            {cap(l)}
          </li>
        ))}
      </ul>
    </div>
  )
}
