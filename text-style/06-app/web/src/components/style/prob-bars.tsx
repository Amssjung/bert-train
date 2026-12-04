import { cn } from '@/lib/utils'
import { labelStyle, percent } from '@/lib/labels'

export function ProbBars({
  probs,
  labels,
  names,
  highlight,
}: {
  probs: Record<string, number>
  labels: string[]
  names: Record<string, string>
  highlight?: string
}) {
  const rows = labels
    .map((label, index) => ({ label, index, value: probs[label] ?? 0 }))
    .sort((a, b) => b.value - a.value)
  return (
    <ul className="space-y-3">
      {rows.map(({ label, index, value }) => {
        const style = labelStyle(label, index)
        const Icon = style.icon
        return (
          <li key={label} className="grid grid-cols-[5.5rem_1fr_3.5rem] items-center gap-3 text-sm">
            <span className={cn('flex items-center gap-2', label === highlight ? 'font-medium' : 'text-muted-foreground')}>
              <Icon className={cn('size-4', style.text)} />
              {names[label] ?? label}
            </span>
            <span className="h-2 overflow-hidden rounded-full bg-muted">
              <span
                className="block h-full rounded-full transition-[width] duration-700 ease-out"
                style={{ width: `${Math.max(value * 100, 0.5)}%`, backgroundColor: style.color }}
              />
            </span>
            <span className="tabular text-right text-muted-foreground">{percent(value)}</span>
          </li>
        )
      })}
    </ul>
  )
}
