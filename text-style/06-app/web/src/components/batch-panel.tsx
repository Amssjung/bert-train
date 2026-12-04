import { useMemo, useRef, useState } from 'react'
import { Download, FileSpreadsheet, FileUp, Loader2, Play, RotateCcw, Type } from 'lucide-react'
import { toast } from 'sonner'

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card'
import { ScrollArea } from '@/components/ui/scroll-area'
import { Table, TableBody, TableCell, TableHead, TableHeader, TableRow } from '@/components/ui/table'
import { Textarea } from '@/components/ui/textarea'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { LabelChip } from '@/components/style/label-chip'
import { api, type Health, type Prediction } from '@/lib/api'
import { backendName, labelStyle, percent } from '@/lib/labels'
import { scoreLabels } from '@/lib/metrics'
import { detectColumns, downloadCsv, parseCsv, parseLines, readText } from '@/lib/table'
import { cn } from '@/lib/utils'

type Source = { name: string; texts: string[]; truth: string[] | null; textColumn: string; labelColumn?: string }
type Row = Prediction & { truth: string | null }
type Filter = 'all' | 'wrong' | 'unsure'

const SHOWN_ROWS = 300
const UNSURE = 0.6

export function BatchPanel({ health, backend, online }: { health: Health | null; backend: string; online: boolean }) {
  const [mode, setMode] = useState<'file' | 'paste'>('file')
  const [pasted, setPasted] = useState('')
  const [source, setSource] = useState<Source | null>(null)
  const [rows, setRows] = useState<Row[] | null>(null)
  const [progress, setProgress] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [dragging, setDragging] = useState(false)
  const [filter, setFilter] = useState<Filter>('all')
  const [usedBackend, setUsedBackend] = useState(backend)
  const input = useRef<HTMLInputElement>(null)

  const labels = useMemo(() => health?.labels ?? [], [health])
  const names = health?.display_names ?? {}

  async function loadFile(file: File) {
    setError(null)
    setRows(null)
    try {
      const table = parseCsv(await readText(file))
      if (!table.columns.length || !table.rows.length) throw new Error('文件里没有读到数据行，第一行需要是表头。')
      const { textColumn, labelColumn } = detectColumns(table, labels)
      const kept = table.rows.filter((row) => (row[textColumn] ?? '').trim())
      setSource({
        name: file.name,
        texts: kept.map((row) => row[textColumn].trim()),
        truth: labelColumn ? kept.map((row) => (row[labelColumn] ?? '').trim()) : null,
        textColumn,
        labelColumn,
      })
    } catch (exc) {
      setSource(null)
      setError(exc instanceof Error ? exc.message : String(exc))
    }
  }

  function loadPasted() {
    const table = parseLines(pasted)
    setRows(null)
    setError(null)
    setSource({ name: '粘贴的文本', texts: table.rows.map((row) => row.text), truth: null, textColumn: 'text' })
  }

  async function run() {
    if (!source || !health) return
    setError(null)
    setRows(null)
    setProgress(0)
    setUsedBackend(backend)
    const results: Prediction[] = []
    try {
      for (let start = 0; start < source.texts.length; start += health.max_batch) {
        const chunk = source.texts.slice(start, start + health.max_batch)
        const response = await api.predictBatch(chunk, backend)
        results.push(...response.results)
        setProgress(results.length / source.texts.length)
      }
      setRows(results.map((result, index) => ({ ...result, truth: source.truth?.[index] ?? null })))
      setFilter('all')
    } catch (exc) {
      setError(exc instanceof Error ? exc.message : String(exc))
    } finally {
      setProgress(null)
    }
  }

  function reset() {
    setSource(null)
    setRows(null)
    setError(null)
    setPasted('')
    if (input.current) input.current.value = ''
  }

  function exportRows() {
    if (!rows) return
    downloadCsv(
      'text_style_predictions.csv',
      rows.map((row) => ({
        text: row.text,
        ...(row.truth !== null ? { label: row.truth } : {}),
        predicted: row.label,
        predicted_name: row.display,
        confidence: row.confidence.toFixed(4),
        ...Object.fromEntries(labels.map((label) => [`prob_${label}`, (row.probs[label] ?? 0).toFixed(4)])),
      })),
    )
    toast.success('已导出 text_style_predictions.csv')
  }

  function downloadTemplate() {
    downloadCsv(
      'text_style_template.csv',
      labels.map((label) => ({ text: health?.examples[label] ?? '', label })),
    )
  }

  const summary = useMemo(() => {
    if (!rows) return null
    const counts = Object.fromEntries(labels.map((label) => [label, 0]))
    rows.forEach((row) => (counts[row.label] = (counts[row.label] ?? 0) + 1))
    const meanConfidence = rows.reduce((sum, row) => sum + row.confidence, 0) / rows.length
    const unsure = rows.filter((row) => row.confidence < UNSURE).length
    const labelled = rows.filter((row) => row.truth)
    const scores = labelled.length
      ? scoreLabels(
          labelled.map((row) => row.truth as string),
          labelled.map((row) => row.label),
          labels,
        )
      : null
    const wrong = labelled.filter((row) => row.truth !== row.label).length
    return { counts, meanConfidence, unsure, scores, wrong, labelled: labelled.length }
  }, [rows, labels])

  const visible = useMemo(() => {
    if (!rows) return []
    const indexed = rows.map((row, index) => ({ row, index }))
    if (filter === 'wrong') return indexed.filter(({ row }) => row.truth && row.truth !== row.label)
    if (filter === 'unsure') return indexed.filter(({ row }) => row.confidence < UNSURE)
    return indexed
  }, [rows, filter])

  const running = progress !== null

  return (
    <div className="space-y-6">
      <Card className="shadow-sm">
        <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-start sm:justify-between">
          <div className="space-y-1.5">
            <CardTitle className="text-base">批量识别</CardTitle>
            <CardDescription>
              上传 CSV（需要表头，文本列叫 text 或放在第一列）。带 label 列时会顺便算准确率和 Macro-F1。
            </CardDescription>
          </div>
          <ToggleGroup
            type="single"
            variant="outline"
            size="sm"
            value={mode}
            onValueChange={(value) => value && setMode(value as 'file' | 'paste')}
          >
            <ToggleGroupItem value="file">
              <FileUp />
              上传文件
            </ToggleGroupItem>
            <ToggleGroupItem value="paste">
              <Type />
              粘贴多行
            </ToggleGroupItem>
          </ToggleGroup>
        </CardHeader>
        <CardContent className="space-y-4">
          {!source && mode === 'file' && (
            <label
              onDragOver={(event) => {
                event.preventDefault()
                setDragging(true)
              }}
              onDragLeave={() => setDragging(false)}
              onDrop={(event) => {
                event.preventDefault()
                setDragging(false)
                const file = event.dataTransfer.files[0]
                if (file) void loadFile(file)
              }}
              className={cn(
                'flex cursor-pointer flex-col items-center justify-center gap-3 rounded-xl border-2 border-dashed px-6 py-12 text-center transition',
                dragging ? 'border-primary bg-primary/5' : 'hover:border-foreground/25 hover:bg-muted/40',
              )}
            >
              <span className="grid size-12 place-items-center rounded-xl bg-primary/10 text-primary">
                <FileSpreadsheet className="size-6" />
              </span>
              <span className="space-y-1">
                <span className="block font-medium">把 CSV 拖到这里，或点击选择文件</span>
                <span className="block text-sm text-muted-foreground">UTF-8 和 Excel 默认的 GBK 编码都可以</span>
              </span>
              <input
                ref={input}
                type="file"
                accept=".csv,text/csv"
                className="sr-only"
                onChange={(event) => {
                  const file = event.target.files?.[0]
                  if (file) void loadFile(file)
                }}
              />
            </label>
          )}
          {!source && mode === 'paste' && (
            <div className="space-y-3">
              <Textarea
                value={pasted}
                onChange={(event) => setPasted(event.target.value)}
                placeholder={'每行一段文本，例如：\n新华社北京电 国家统计局今天发布数据……\n哎你说咱周末去哪儿玩啊？'}
                className="min-h-44 text-[15px] leading-relaxed"
              />
              <div className="flex justify-end">
                <Button variant="secondary" disabled={!pasted.trim()} onClick={loadPasted}>
                  使用这些文本
                </Button>
              </div>
            </div>
          )}
          {!source && mode === 'file' && (
            <p className="text-xs text-muted-foreground">
              不确定格式？
              <Button variant="link" size="xs" className="px-1" onClick={downloadTemplate} disabled={!health}>
                下载示例 CSV
              </Button>
            </p>
          )}

          {source && (
            <div className="flex flex-col gap-4 rounded-xl border bg-muted/30 p-4 sm:flex-row sm:items-center sm:justify-between">
              <div className="flex items-center gap-3">
                <span className="grid size-10 place-items-center rounded-lg bg-background ring-1 ring-border">
                  <FileSpreadsheet className="size-5 text-muted-foreground" />
                </span>
                <div className="min-w-0">
                  <p className="truncate font-medium">{source.name}</p>
                  <p className="text-xs text-muted-foreground">
                    {source.texts.length} 条文本 · 文本列 <code className="font-mono">{source.textColumn}</code>
                    {source.labelColumn ? (
                      <>
                        {' '}
                        · 标注列 <code className="font-mono">{source.labelColumn}</code>
                      </>
                    ) : (
                      ' · 没有标注列'
                    )}
                  </p>
                </div>
              </div>
              <div className="flex gap-2">
                <Button variant="outline" onClick={reset} disabled={running}>
                  <RotateCcw />
                  换一份
                </Button>
                <Button onClick={() => void run()} disabled={!online || running || !source.texts.length}>
                  {running ? <Loader2 className="animate-spin" /> : <Play />}
                  {running ? '识别中' : `用 ${backendName(backend)} 识别`}
                </Button>
              </div>
            </div>
          )}

          {running && (
            <div className="space-y-2">
              <div className="h-1.5 overflow-hidden rounded-full bg-muted">
                <div className="h-full rounded-full bg-primary transition-[width] duration-300" style={{ width: percent(progress ?? 0) }} />
              </div>
              <p className="tabular text-xs text-muted-foreground">已完成 {percent(progress ?? 0, 0)}</p>
            </div>
          )}

          {error && (
            <Alert variant="destructive">
              <AlertTitle>处理失败</AlertTitle>
              <AlertDescription>{error}</AlertDescription>
            </Alert>
          )}
        </CardContent>
      </Card>

      {rows && summary && (
        <>
          <div className="grid grid-cols-2 gap-4 lg:grid-cols-4">
            <Stat label="样本数" value={rows.length.toLocaleString()} note={`模型 ${backendName(usedBackend)}`} />
            <Stat label="平均置信度" value={percent(summary.meanConfidence)} note={`${summary.unsure} 条低于 ${percent(UNSURE, 0)}`} />
            {summary.scores ? (
              <>
                <Stat label="准确率" value={percent(summary.scores.accuracy, 2)} note={`${summary.wrong} 条判错`} />
                <Stat label="Macro-F1" value={summary.scores.macroF1.toFixed(4)} note={`按 ${summary.labelled} 条标注计算`} />
              </>
            ) : (
              <Card className="col-span-2 justify-center shadow-sm">
                <CardContent className="text-sm text-muted-foreground">
                  文件里没有标注列，所以不算准确率。加一列 label（取值 {labels.join(' / ')}）就能看到。
                </CardContent>
              </Card>
            )}
          </div>

          <Card className="shadow-sm">
            <CardHeader>
              <CardTitle className="text-base">预测分布</CardTitle>
            </CardHeader>
            <CardContent className="space-y-4">
              <div className="flex h-3 overflow-hidden rounded-full bg-muted">
                {labels.map((label, index) => (
                  <div
                    key={label}
                    style={{ width: percent(summary.counts[label] / rows.length), backgroundColor: labelStyle(label, index).color }}
                  />
                ))}
              </div>
              <div className="flex flex-wrap gap-x-6 gap-y-2 text-sm">
                {labels.map((label, index) => (
                  <span key={label} className="flex items-center gap-2">
                    <span className="size-2.5 rounded-sm" style={{ backgroundColor: labelStyle(label, index).color }} />
                    {names[label] ?? label}
                    <span className="tabular text-muted-foreground">
                      {summary.counts[label]}（{percent(summary.counts[label] / rows.length, 0)}）
                    </span>
                  </span>
                ))}
              </div>
            </CardContent>
          </Card>

          <Card className="shadow-sm">
            <CardHeader className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <CardTitle className="text-base">逐条结果</CardTitle>
              <div className="flex flex-wrap items-center gap-2">
                <ToggleGroup
                  type="single"
                  variant="outline"
                  size="sm"
                  value={filter}
                  onValueChange={(value) => value && setFilter(value as Filter)}
                >
                  <ToggleGroupItem value="all">全部</ToggleGroupItem>
                  {summary.scores && <ToggleGroupItem value="wrong">判错 {summary.wrong}</ToggleGroupItem>}
                  <ToggleGroupItem value="unsure">低置信 {summary.unsure}</ToggleGroupItem>
                </ToggleGroup>
                <Button variant="outline" size="sm" onClick={exportRows}>
                  <Download />
                  导出 CSV
                </Button>
              </div>
            </CardHeader>
            <CardContent>
              {visible.length === 0 ? (
                <p className="py-10 text-center text-sm text-muted-foreground">没有符合条件的行。</p>
              ) : (
                <ScrollArea className="h-[28rem] rounded-lg border">
                  <Table>
                    <TableHeader className="sticky top-0 z-10 bg-card">
                      <TableRow>
                        <TableHead className="w-12">#</TableHead>
                        <TableHead>文本</TableHead>
                        {summary.scores && <TableHead className="w-24">标注</TableHead>}
                        <TableHead className="w-24">预测</TableHead>
                        <TableHead className="w-20 text-right">置信度</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {visible.slice(0, SHOWN_ROWS).map(({ row, index }) => {
                        const wrong = row.truth && row.truth !== row.label
                        return (
                          <TableRow key={index} className={cn(wrong && 'bg-destructive/5')}>
                            <TableCell className="tabular text-muted-foreground">{index + 1}</TableCell>
                            <TableCell className="max-w-0 truncate" title={row.text}>
                              {row.text}
                            </TableCell>
                            {summary.scores && (
                              <TableCell>
                                {row.truth && (
                                  <LabelChip label={row.truth} name={names[row.truth] ?? row.truth} index={labels.indexOf(row.truth)} />
                                )}
                              </TableCell>
                            )}
                            <TableCell>
                              <LabelChip label={row.label} name={row.display} index={labels.indexOf(row.label)} />
                            </TableCell>
                            <TableCell
                              className={cn('tabular text-right', row.confidence < UNSURE && 'text-amber-600 dark:text-amber-400')}
                            >
                              {percent(row.confidence)}
                            </TableCell>
                          </TableRow>
                        )
                      })}
                    </TableBody>
                  </Table>
                </ScrollArea>
              )}
              {visible.length > SHOWN_ROWS && (
                <p className="mt-3 text-xs text-muted-foreground">
                  只显示前 {SHOWN_ROWS} 行，共 {visible.length} 行；完整结果请导出 CSV。
                </p>
              )}
            </CardContent>
          </Card>
        </>
      )}
    </div>
  )
}

function Stat({ label, value, note }: { label: string; value: string; note?: string }) {
  return (
    <Card className="gap-1 shadow-sm">
      <CardContent className="space-y-1">
        <p className="text-sm text-muted-foreground">{label}</p>
        <p className="tabular text-2xl font-semibold tracking-tight">{value}</p>
        {note && <p className="text-xs text-muted-foreground">{note}</p>}
      </CardContent>
    </Card>
  )
}
