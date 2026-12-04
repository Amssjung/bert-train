import { useEffect, useState } from 'react'
import { CheckCircle2, CircleAlert, Gauge, Layers, RefreshCw, Terminal } from 'lucide-react'

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Badge } from '@/components/ui/badge'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { Skeleton } from '@/components/ui/skeleton'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { api, type EpochLog, type Health, type Metrics, type ModelsInfo } from '@/lib/api'
import { labelStyle } from '@/lib/labels'
import { cn } from '@/lib/utils'

export function ModelsPanel({ health, online }: { health: Health | null; online: boolean }) {
  const [info, setInfo] = useState<ModelsInfo | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)

  async function load() {
    setLoading(true)
    setError(null)
    try {
      setInfo(await api.models())
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc))
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    if (online) void load()
  }, [online, health?.run])

  if (error) {
    return (
      <Alert variant="destructive">
        <CircleAlert />
        <AlertTitle>读取模型信息失败</AlertTitle>
        <AlertDescription>{error}</AlertDescription>
      </Alert>
    )
  }
  if (!info) {
    return (
      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {[0, 1, 2, 3].map((key) => (
          <Skeleton key={key} className="h-28 rounded-xl" />
        ))}
        <Skeleton className="h-72 rounded-xl sm:col-span-2" />
        <Skeleton className="h-72 rounded-xl sm:col-span-2" />
      </div>
    )
  }

  const names = health?.display_names ?? {}
  const args = info.train_args ?? {}
  const detail = info.test ?? info.val
  const detailSplit = info.test ? '测试集' : '验证集'
  const ensembleTest = info.ensemble?.test_macro_f1?.ensemble

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-3 sm:flex-row sm:items-end sm:justify-between">
        <div className="space-y-2">
          <div className="flex flex-wrap items-center gap-2">
            <h2 className="text-lg font-semibold tracking-tight">{info.run}</h2>
            {typeof args.model_path === 'string' && <Badge variant="secondary">{shortModel(args.model_path)}</Badge>}
          </div>
          <div className="flex flex-wrap gap-1.5">
            {settingChips(args, info.val?.best_epoch).map((chip) => (
              <Badge key={chip} variant="outline" className="font-normal text-muted-foreground">
                {chip}
              </Badge>
            ))}
          </div>
        </div>
        <Button variant="outline" size="sm" onClick={() => void load()} disabled={loading}>
          <RefreshCw className={cn(loading && 'animate-spin')} />
          重新读取
        </Button>
      </div>

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <Stat label="验证集 Macro-F1" value={fmt(info.val?.macro_f1)} note="用来挑模型" />
        <Stat
          label="测试集 Macro-F1"
          value={fmt(info.test?.macro_f1)}
          note={
            info.test?.macro_f1_95ci
              ? `95% 区间 ${info.test.macro_f1_95ci[0].toFixed(3)} – ${info.test.macro_f1_95ci[1].toFixed(3)}`
              : '运行 04-bert/evaluate.py 后显示'
          }
        />
        <Stat
          label="融合 Macro-F1（测试集）"
          value={fmt(ensembleTest)}
          note={
            info.ensemble
              ? `${info.ensemble.runs?.length ?? 1} 个种子 × ${info.ensemble.weight.toFixed(2)} + LR`
              : '运行 04-bert/ensemble.py 后显示'
          }
        />
        <Stat
          label="基线（验证集）"
          value={fmt(info.baselines.fasttext ?? info.baselines.linear)}
          note={`LR ${fmt(info.baselines.linear)} · fastText ${fmt(info.baselines.fasttext)}`}
        />
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
        <Card className="shadow-sm">
          <CardHeader>
            <CardTitle className="text-base">各类表现</CardTitle>
            <CardDescription>{detailSplit}上每一类的 F1、精确率和召回率</CardDescription>
          </CardHeader>
          <CardContent>
            {detail ? <PerLabel metrics={detail} names={names} /> : <Empty>还没有评估结果。</Empty>}
          </CardContent>
        </Card>

        <Card className="shadow-sm">
          <CardHeader>
            <CardTitle className="text-base">混淆矩阵</CardTitle>
            <CardDescription>{detailSplit}：行是真实类别，列是预测类别</CardDescription>
          </CardHeader>
          <CardContent>
            {detail ? <Confusion metrics={detail} names={names} /> : <Empty>还没有评估结果。</Empty>}
          </CardContent>
        </Card>
      </div>

      <div className="grid grid-cols-1 gap-6 lg:grid-cols-[minmax(0,2fr)_minmax(0,3fr)]">
        <Card className="shadow-sm">
          <CardHeader>
            <CardTitle className="text-base">训练过程</CardTitle>
            <CardDescription>每轮结束时的验证集 Macro-F1</CardDescription>
          </CardHeader>
          <CardContent>
            {info.val?.history?.length ? (
              <Curve history={info.val.history} best={info.val.best_epoch} />
            ) : (
              <Empty>没有训练记录。</Empty>
            )}
          </CardContent>
        </Card>

        <Card className="shadow-sm">
          <CardHeader>
            <CardTitle className="flex items-center gap-2 text-base">
              <Layers className="size-4 text-muted-foreground" />
              压缩对比
            </CardTitle>
            <CardDescription>测试集 Macro-F1、模型大小，以及 CPU 上单条请求的延迟</CardDescription>
          </CardHeader>
          <CardContent>
            {info.benchmark ? (
              <Compression benchmark={info.benchmark} />
            ) : (
              <Empty>
                运行 <code className="font-mono">05-model-compression/benchmark.py</code> 后显示。
              </Empty>
            )}
          </CardContent>
        </Card>
      </div>
      <p className="text-xs text-muted-foreground">
        测试集只有几百条，两个分数相差在 95% 区间之内时，不能说哪个更好。
      </p>
    </div>
  )
}

function fmt(value: number | null | undefined) {
  return value === null || value === undefined ? '—' : value.toFixed(4)
}

function shortModel(path: string) {
  return path.replace(/\\/g, '/').split('/').filter(Boolean).slice(-1)[0] ?? path
}

function settingChips(args: Record<string, unknown>, bestEpoch?: number) {
  const chips: string[] = []
  if (args.max_length) chips.push(`max_length ${args.max_length}`)
  if (args.lr) chips.push(`lr ${args.lr}`)
  if (args.epochs) chips.push(bestEpoch ? `最好在第 ${bestEpoch}/${args.epochs} 轮` : `${args.epochs} 轮`)
  if (Number(args.label_smoothing) > 0) chips.push(`label smoothing ${args.label_smoothing}`)
  if (Number(args.fgm_epsilon) > 0) chips.push(`FGM ε ${args.fgm_epsilon}`)
  if (args.seed !== undefined) chips.push(`seed ${args.seed}`)
  return chips
}

function Stat({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <Card className="shadow-sm">
      <CardContent className="space-y-1">
        <p className="text-sm text-muted-foreground">{label}</p>
        <p className="tabular text-3xl font-semibold tracking-tight">{value}</p>
        <p className="text-xs text-muted-foreground">{note}</p>
      </CardContent>
    </Card>
  )
}

function Empty({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex min-h-40 flex-col items-center justify-center gap-2 rounded-lg border border-dashed text-center text-sm text-muted-foreground">
      <Terminal className="size-4" />
      <p>{children}</p>
    </div>
  )
}

function PerLabel({ metrics, names }: { metrics: Metrics; names: Record<string, string> }) {
  return (
    <ul className="space-y-4">
      {metrics.labels.map((label, index) => {
        const score = metrics.per_label[label]
        const style = labelStyle(label, index)
        const Icon = style.icon
        return (
          <li key={label} className="space-y-1.5">
            <div className="flex items-center justify-between text-sm">
              <span className="flex items-center gap-2 font-medium">
                <Icon className={cn('size-4', style.text)} />
                {names[label] ?? label}
                <span className="text-xs font-normal text-muted-foreground">{score.support} 条</span>
              </span>
              <span className="tabular font-medium">{score.f1.toFixed(3)}</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-muted">
              <div className="h-full rounded-full" style={{ width: `${score.f1 * 100}%`, backgroundColor: style.color }} />
            </div>
            <p className="tabular text-xs text-muted-foreground">
              精确率 {score.precision.toFixed(3)} · 召回率 {score.recall.toFixed(3)}
            </p>
          </li>
        )
      })}
    </ul>
  )
}

function Confusion({ metrics, names }: { metrics: Metrics; names: Record<string, string> }) {
  const { labels, confusion_matrix: matrix } = metrics
  return (
    <div className="overflow-x-auto">
      <div
        className="grid min-w-[20rem] gap-1 text-xs"
        style={{ gridTemplateColumns: `4.5rem repeat(${labels.length}, minmax(0, 1fr))` }}
      >
        <span />
        {labels.map((label) => (
          <span key={label} className="pb-1 text-center text-muted-foreground">
            {names[label] ?? label}
          </span>
        ))}
        {matrix.map((row, i) => {
          const total = row.reduce((sum, value) => sum + value, 0) || 1
          return [
            <span key={`label-${labels[i]}`} className="flex items-center text-muted-foreground">
              {names[labels[i]] ?? labels[i]}
            </span>,
            ...row.map((value, j) => {
              const share = value / total
              const diagonal = i === j
              return (
                <div
                  key={`${i}-${j}`}
                  title={`真实 ${names[labels[i]] ?? labels[i]} → 预测 ${names[labels[j]] ?? labels[j]}：${value} 条（${(share * 100).toFixed(1)}%）`}
                  className="relative grid aspect-[4/3] place-items-center overflow-hidden rounded-md bg-muted/50"
                >
                  <span
                    className={cn('absolute inset-0', diagonal ? 'bg-primary' : 'bg-rose-500')}
                    style={{ opacity: diagonal ? 0.15 + share * 0.75 : Math.min(share * 3, 0.85) }}
                  />
                  <span
                    className={cn(
                      'tabular relative text-sm font-medium',
                      diagonal && share > 0.5 ? 'text-primary-foreground' : '',
                      !diagonal && share > 0.2 ? 'text-white' : '',
                    )}
                  >
                    {value}
                  </span>
                </div>
              )
            }),
          ]
        })}
      </div>
    </div>
  )
}

function Curve({ history, best }: { history: EpochLog[]; best?: number }) {
  const width = 320
  const height = 160
  const pad = { left: 36, right: 12, top: 12, bottom: 24 }
  const values = history.map((item) => item.val_macro_f1)
  const low = Math.max(0, Math.floor((Math.min(...values) - 0.02) * 50) / 50)
  const high = Math.min(1, Math.ceil((Math.max(...values) + 0.01) * 50) / 50)
  const x = (index: number) =>
    pad.left + (history.length === 1 ? (width - pad.left - pad.right) / 2 : (index / (history.length - 1)) * (width - pad.left - pad.right))
  const y = (value: number) => pad.top + (1 - (value - low) / (high - low || 1)) * (height - pad.top - pad.bottom)
  const path = history.map((item, index) => `${index ? 'L' : 'M'}${x(index)},${y(item.val_macro_f1)}`).join(' ')
  const ticks = [low, (low + high) / 2, high]
  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="w-full overflow-visible">
      {ticks.map((tick) => (
        <g key={tick}>
          <line x1={pad.left} x2={width - pad.right} y1={y(tick)} y2={y(tick)} className="stroke-border" strokeDasharray="3 3" />
          <text x={pad.left - 6} y={y(tick) + 3} textAnchor="end" className="fill-muted-foreground text-[9px]">
            {tick.toFixed(2)}
          </text>
        </g>
      ))}
      <path d={path} fill="none" className="stroke-primary" strokeWidth={2.5} strokeLinejoin="round" />
      {history.map((item, index) => (
        <g key={item.epoch}>
          <circle
            cx={x(index)}
            cy={y(item.val_macro_f1)}
            r={item.epoch === best ? 5 : 3.5}
            className={item.epoch === best ? 'fill-primary' : 'fill-background stroke-primary'}
            strokeWidth={2}
          />
          <text x={x(index)} y={height - 6} textAnchor="middle" className="fill-muted-foreground text-[9px]">
            第 {item.epoch} 轮
          </text>
          {item.epoch === best && (
            <text x={x(index)} y={y(item.val_macro_f1) - 10} textAnchor="middle" className="fill-foreground text-[10px] font-medium">
              {item.val_macro_f1.toFixed(4)}
            </text>
          )}
        </g>
      ))}
    </svg>
  )
}

function Compression({ benchmark }: { benchmark: NonNullable<ModelsInfo['benchmark']> }) {
  const { rows, tolerance } = benchmark
  const slowest = Math.max(...rows.map((row) => row.cpu_latency_ms))
  const good = rows.slice(1).filter((row) => row.f1_drop <= tolerance && row.speedup > 1.2)
  const pick = good.length ? good.reduce((a, b) => (a.cpu_latency_ms < b.cpu_latency_ms ? a : b)) : null
  return (
    <div className="space-y-4">
      <div className="overflow-x-auto rounded-lg border">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>模型</TableHead>
              <TableHead className="text-right">Macro-F1</TableHead>
              <TableHead className="text-right">大小</TableHead>
              <TableHead className="min-w-36">CPU 延迟</TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            {rows.map((row, index) => (
              <TableRow key={row.model} className={cn(pick?.model === row.model && 'bg-emerald-500/5')}>
                <TableCell className="font-medium">
                  {row.model}
                  {index === 0 && <span className="ml-1.5 text-xs font-normal text-muted-foreground">基准</span>}
                </TableCell>
                <TableCell className="tabular text-right">
                  {row.test_macro_f1.toFixed(4)}
                  {index > 0 && (
                    <span className={cn('ml-1.5 text-xs', row.f1_drop > tolerance ? 'text-rose-500' : 'text-muted-foreground')}>
                      {row.f1_drop > 0 ? '−' : '+'}
                      {Math.abs(row.f1_drop).toFixed(3)}
                    </span>
                  )}
                </TableCell>
                <TableCell className="tabular text-right">{row.size_mb.toFixed(0)} MB</TableCell>
                <TableCell>
                  <div className="flex items-center gap-2">
                    <div className="h-1.5 flex-1 overflow-hidden rounded-full bg-muted">
                      <div className="h-full rounded-full bg-primary/70" style={{ width: `${(row.cpu_latency_ms / slowest) * 100}%` }} />
                    </div>
                    <span className="tabular w-16 text-right text-xs">{row.cpu_latency_ms.toFixed(1)} ms</span>
                  </div>
                </TableCell>
              </TableRow>
            ))}
          </TableBody>
        </Table>
      </div>
      {pick ? (
        <Alert>
          <CheckCircle2 className="text-emerald-500" />
          <AlertTitle>CPU 部署推荐 {pick.model}</AlertTitle>
          <AlertDescription>
            Macro-F1 只差 {pick.f1_drop.toFixed(4)}（容忍 {tolerance}），速度是完整模型的 {pick.speedup.toFixed(1)} 倍，体积{' '}
            {pick.size_mb.toFixed(0)} MB。
          </AlertDescription>
        </Alert>
      ) : (
        <Alert>
          <Gauge />
          <AlertTitle>继续用完整模型</AlertTitle>
          <AlertDescription>
            没有压缩模型能同时做到 Macro-F1 下降不超过 {tolerance}、CPU 上快 1.2 倍以上。
          </AlertDescription>
        </Alert>
      )}
    </div>
  )
}
