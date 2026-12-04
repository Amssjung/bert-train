import { cn } from '@/lib/utils'
import { labelStyle } from '@/lib/labels'

export function LabelChip({
  label,
  name,
  index = 0,
  className,
}: {
  label: string
  name: string
  index?: number
  className?: string
}) {
  const style = labelStyle(label, index)
  return (
    <span
      className={cn(
        'inline-flex items-center gap-1.5 rounded-full px-2 py-0.5 text-xs font-medium ring-1 ring-inset',
        style.soft,
        style.text,
        className,
      )}
    >
      <span className="size-1.5 rounded-full" style={{ backgroundColor: style.color }} />
      {name}
    </span>
  )
}

export function LabelIcon({ label, index = 0, className }: { label: string; index?: number; className?: string }) {
  const style = labelStyle(label, index)
  const Icon = style.icon
  return (
    <span className={cn('grid place-items-center rounded-xl ring-1 ring-inset', style.soft, style.text, className)}>
      <Icon className="size-[55%]" />
    </span>
  )
}
