import { Cpu, MessageCircle, Newspaper, ShoppingBag, Tag, type LucideIcon } from 'lucide-react'

export type LabelStyle = {
  icon: LucideIcon
  color: string
  text: string
  soft: string
  hint: string
}

const KNOWN: Record<string, LabelStyle> = {
  ecomm: {
    icon: ShoppingBag,
    color: '#f59e0b',
    text: 'text-amber-600 dark:text-amber-400',
    soft: 'bg-amber-500/10 ring-amber-500/20',
    hint: '商品标题、规格描述',
  },
  news: {
    icon: Newspaper,
    color: '#0ea5e9',
    text: 'text-sky-600 dark:text-sky-400',
    soft: 'bg-sky-500/10 ring-sky-500/20',
    hint: '新闻报道、公文、百科',
  },
  tech: {
    icon: Cpu,
    color: '#8b5cf6',
    text: 'text-violet-600 dark:text-violet-400',
    soft: 'bg-violet-500/10 ring-violet-500/20',
    hint: '技术文档、论文摘要',
  },
  spoken: {
    icon: MessageCircle,
    color: '#10b981',
    text: 'text-emerald-600 dark:text-emerald-400',
    soft: 'bg-emerald-500/10 ring-emerald-500/20',
    hint: '对话、客服、字幕',
  },
}

const FALLBACK: LabelStyle[] = [
  { icon: Tag, color: '#f43f5e', text: 'text-rose-600 dark:text-rose-400', soft: 'bg-rose-500/10 ring-rose-500/20', hint: '' },
  { icon: Tag, color: '#14b8a6', text: 'text-teal-600 dark:text-teal-400', soft: 'bg-teal-500/10 ring-teal-500/20', hint: '' },
  { icon: Tag, color: '#64748b', text: 'text-slate-600 dark:text-slate-400', soft: 'bg-slate-500/10 ring-slate-500/20', hint: '' },
]

export function labelStyle(label: string, index = 0): LabelStyle {
  return KNOWN[label] ?? FALLBACK[index % FALLBACK.length]
}

const BACKEND_NAMES: Record<string, string> = {
  bert: 'BERT',
  ensemble: '融合',
  'bert-int8': 'BERT int8',
  bilstm: 'BiLSTM',
}

const BACKEND_ORDER = ['bert', 'ensemble', 'bert-int8', 'bilstm']

export function backendName(backend: string) {
  return BACKEND_NAMES[backend] ?? backend
}

export function sortBackends(backends: string[]) {
  const rank = (name: string) => {
    const index = BACKEND_ORDER.indexOf(name)
    return index === -1 ? BACKEND_ORDER.length : index
  }
  return [...backends].sort((a, b) => rank(a) - rank(b))
}

export function percent(value: number, digits = 1) {
  return `${(value * 100).toFixed(digits)}%`
}
