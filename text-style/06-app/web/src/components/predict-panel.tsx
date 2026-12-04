import { useEffect, useRef, useState } from 'react'
import { ArrowRight, Clock, History, Loader2, Sparkles, Trash2, X } from 'lucide-react'

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Kbd } from '@/components/ui/kbd'
import { Skeleton } from '@/components/ui/skeleton'
import { Textarea } from '@/components/ui/textarea'
import { ConfidenceRing } from '@/components/style/confidence-ring'
import { LabelChip, LabelIcon } from '@/components/style/label-chip'
import { ProbBars } from '@/components/style/prob-bars'
import { api, type Health, type PredictResponse } from '@/lib/api'
import { backendName, labelStyle, percent } from '@/lib/labels'
import { cn } from '@/lib/utils'

type HistoryItem = {
  id: number
  text: string
  label: string
  confidence: number
  backend: string
}

const HISTORY_KEY = 'text-style-history'

function loadHistory(): HistoryItem[] {
  try {
    return JSON.parse(localStorage.getItem(HISTORY_KEY) ?? '[]')
  } catch {
    return []
  }
}

function verdict(result: PredictResponse, names: Record<string, string>) {
  const ranked = Object.entries(result.probs).sort((a, b) => b[1] - a[1])
  const [, second] = ranked
  if (result.confidence >= 0.9) return '模型很确定。'
  if (result.confidence >= 0.6) return `比较确定，其次像${names[second[0]] ?? second[0]}（${percent(second[1])}）。`
  return `拿不准：${names[second[0]] ?? second[0]}的概率也有 ${percent(second[1])}，这段文字两种风格都沾一点。`
}

export function PredictPanel({ health, backend, online }: { health: Health | null; backend: string; online: boolean }) {
  const [text, setText] = useState('')
  const [result, setResult] = useState<PredictResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [history, setHistory] = useState<HistoryItem[]>(loadHistory)
  const textarea = useRef<HTMLTextAreaElement>(null)

  useEffect(() => {
    localStorage.setItem(HISTORY_KEY, JSON.stringify(history))
  }, [history])

  const labels = health?.labels ?? []
  const names = health?.display_names ?? {}
  const maxChars = health?.max_chars ?? 5000
  const trimmed = text.trim()
  const tooLong = trimmed.length > maxChars
  const canSubmit = online && !!health && trimmed.length > 0 && !tooLong && !loading

  async function submit(value = trimmed) {
    if (!value || !health) return
    setLoading(true)
    setError(null)
    try {
      const response = await api.predict(value, backend)
      setResult(response)
      setHistory((items) =>
        [
          { id: Date.now(), text: value, label: response.label, confidence: response.confidence, backend: response.backend },
          ...items.filter((item) => item.text !== value),
        ].slice(0, 8),
      )
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc))
    } finally {
      setLoading(false)
    }
  }

  function pickExample(value: string) {
    setText(value)
    textarea.current?.focus()
    if (online) void submit(value)
  }

  return (
    <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
      <div className="space-y-6">
        <Card className="shadow-sm">
          <CardHeader>
            <CardTitle className="text-base">输入一段中文</CardTitle>
            <CardDescription>商品标题、新闻句子、技术文档、聊天记录都可以，越像日常真实的文本越准。</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            <div className="flex flex-wrap gap-2">
              {labels.map((label, index) => {
                const example = health?.examples[label]
                if (!example) return null
                const style = labelStyle(label, index)
                const Icon = style.icon
                return (
                  <button
                    key={label}
                    type="button"
                    onClick={() => pickExample(example)}
                    className="group inline-flex items-center gap-1.5 rounded-full border bg-background px-3 py-1 text-xs text-muted-foreground transition hover:border-foreground/20 hover:text-foreground"
                  >
                    <Icon className={cn('size-3.5', style.text)} />
                    {names[label] ?? label}示例
                  </button>
                )
              })}
              {!health && [0, 1, 2, 3].map((key) => <Skeleton key={key} className="h-7 w-20 rounded-full" />)}
            </div>
            <div className="relative">
              <Textarea
                ref={textarea}
                value={text}
                onChange={(event) => setText(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === 'Enter' && (event.ctrlKey || event.metaKey) && canSubmit) {
                    event.preventDefault()
                    void submit()
                  }
                }}
                placeholder="例如：2024夏季新款冰丝阔腿裤女高腰垂感宽松显瘦……"
                className="min-h-52 resize-y pb-8 text-[15px] leading-relaxed"
                aria-label="待识别的文本"
              />
              {text && (
                <Button
                  variant="ghost"
                  size="icon-xs"
                  className="absolute top-2 right-2 text-muted-foreground"
                  onClick={() => {
                    setText('')
                    textarea.current?.focus()
                  }}
                  aria-label="清空"
                >
                  <X />
                </Button>
              )}
              <span
                className={cn(
                  'tabular pointer-events-none absolute right-3 bottom-2 text-xs',
                  tooLong ? 'text-destructive' : 'text-muted-foreground',
                )}
              >
                {trimmed.length} / {maxChars}
              </span>
            </div>
            <div className="flex flex-wrap items-center justify-between gap-3">
              <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
                <Kbd>Ctrl</Kbd>+<Kbd>Enter</Kbd> 快速识别
              </p>
              <Button size="lg" className="px-5" disabled={!canSubmit} onClick={() => void submit()}>
                {loading ? <Loader2 className="animate-spin" /> : <Sparkles />}
                {loading ? '识别中' : '识别文风'}
              </Button>
            </div>
          </CardContent>
        </Card>

        {history.length > 0 && (
          <Card className="shadow-sm">
            <CardHeader className="flex flex-row items-center justify-between">
              <CardTitle className="flex items-center gap-2 text-base">
                <History className="size-4 text-muted-foreground" />
                最近识别
              </CardTitle>
              <Button variant="ghost" size="xs" className="text-muted-foreground" onClick={() => setHistory([])}>
                <Trash2 />
                清空
              </Button>
            </CardHeader>
            <CardContent className="-mx-2">
              <ul className="divide-y">
                {history.map((item) => (
                  <li key={item.id}>
                    <button
                      type="button"
                      onClick={() => setText(item.text)}
                      className="flex w-full items-center gap-3 rounded-lg px-2 py-2.5 text-left transition hover:bg-muted/60"
                    >
                      <LabelChip
                        label={item.label}
                        name={names[item.label] ?? item.label}
                        index={labels.indexOf(item.label)}
                        className="shrink-0"
                      />
                      <span className="min-w-0 flex-1 truncate text-sm">{item.text}</span>
                      <span className="tabular shrink-0 text-xs text-muted-foreground">{percent(item.confidence, 0)}</span>
                    </button>
                  </li>
                ))}
              </ul>
            </CardContent>
          </Card>
        )}
      </div>

      <ResultCard result={result} loading={loading} error={error} labels={labels} names={names} />
    </div>
  )
}

function ResultCard({
  result,
  loading,
  error,
  labels,
  names,
}: {
  result: PredictResponse | null
  loading: boolean
  error: string | null
  labels: string[]
  names: Record<string, string>
}) {
  if (error) {
    return (
      <Card className="shadow-sm">
        <CardContent>
          <Alert variant="destructive">
            <AlertTitle>识别失败</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        </CardContent>
      </Card>
    )
  }
  if (loading && !result) {
    return (
      <Card className="shadow-sm">
        <CardContent className="space-y-6">
          <div className="flex items-center justify-between">
            <div className="space-y-3">
              <Skeleton className="h-4 w-20" />
              <Skeleton className="h-10 w-32" />
            </div>
            <Skeleton className="size-26 rounded-full" />
          </div>
          {[0, 1, 2, 3].map((key) => (
            <Skeleton key={key} className="h-3 w-full" />
          ))}
        </CardContent>
      </Card>
    )
  }
  if (!result) {
    return (
      <Card className="border-dashed bg-transparent shadow-none">
        <CardContent className="flex min-h-80 flex-col items-center justify-center gap-5 text-center">
          <div className="flex -space-x-2">
            {labels.map((label, index) => (
              <span key={label} className="rounded-xl bg-background ring-2 ring-background">
                <LabelIcon label={label} index={index} className="size-11" />
              </span>
            ))}
          </div>
          <div className="space-y-1.5">
            <p className="font-medium">结果会显示在这里</p>
            <p className="max-w-xs text-sm text-muted-foreground">
              粘贴一段文字，或者点左边的示例。模型会给出类别，以及每一类的概率。
            </p>
          </div>
          <div className="grid w-full max-w-sm grid-cols-2 gap-2 text-left">
            {labels.map((label, index) => (
              <div key={label} className="rounded-lg border bg-background/60 px-3 py-2">
                <LabelChip label={label} name={names[label] ?? label} index={index} />
                <p className="mt-1 text-xs text-muted-foreground">{labelStyle(label, index).hint}</p>
              </div>
            ))}
          </div>
        </CardContent>
      </Card>
    )
  }

  const index = labels.indexOf(result.label)
  const style = labelStyle(result.label, index)
  return (
    <Card className={cn('relative overflow-hidden shadow-sm transition-opacity', loading && 'opacity-60')}>
      <div
        className="pointer-events-none absolute -top-24 -right-24 size-64 rounded-full opacity-20 blur-3xl"
        style={{ backgroundColor: style.color }}
      />
      <CardContent className="relative space-y-7">
        <div className="flex items-start justify-between gap-4">
          <div className="space-y-3">
            <p className="text-sm text-muted-foreground">识别结果</p>
            <div className="flex items-center gap-3">
              <LabelIcon label={result.label} index={index} className="size-12" />
              <div>
                <p className={cn('text-4xl font-semibold tracking-tight', style.text)}>{result.display}</p>
                <p className="font-mono text-xs text-muted-foreground">{result.label}</p>
              </div>
            </div>
            <p className="max-w-xs text-sm text-muted-foreground">{verdict(result, names)}</p>
          </div>
          <ConfidenceRing value={result.confidence} color={style.color} />
        </div>

        <div className="space-y-3">
          <p className="text-sm font-medium">各类概率</p>
          <ProbBars probs={result.probs} labels={labels} names={names} highlight={result.label} />
        </div>

        <div className="flex flex-wrap items-center gap-x-4 gap-y-1 border-t pt-4 text-xs text-muted-foreground">
          <span className="flex items-center gap-1.5">
            <ArrowRight className="size-3.5" />
            模型 {backendName(result.backend)}
          </span>
          <span className="tabular flex items-center gap-1.5">
            <Clock className="size-3.5" />
            推理 {result.model_time_ms.toFixed(1)} ms
          </span>
          <span className="tabular">{result.text.length} 字</span>
        </div>
      </CardContent>
    </Card>
  )
}
