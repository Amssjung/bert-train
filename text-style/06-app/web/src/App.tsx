import { useCallback, useEffect, useState } from 'react'
import { BarChart3, FileStack, Moon, RefreshCw, ScanText, Sun } from 'lucide-react'

import { Alert, AlertDescription, AlertTitle } from '@/components/ui/alert'
import { Button } from '@/components/ui/button'
import { Toaster } from '@/components/ui/sonner'
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@/components/ui/tabs'
import { ToggleGroup, ToggleGroupItem } from '@/components/ui/toggle-group'
import { Tooltip, TooltipContent, TooltipProvider, TooltipTrigger } from '@/components/ui/tooltip'
import { BatchPanel } from '@/components/batch-panel'
import { ModelsPanel } from '@/components/models-panel'
import { PredictPanel } from '@/components/predict-panel'
import { api, type Health } from '@/lib/api'
import { backendName, sortBackends } from '@/lib/labels'
import { cn } from '@/lib/utils'

type Status = 'loading' | 'online' | 'offline'

function useTheme() {
  const [dark, setDark] = useState(() => document.documentElement.classList.contains('dark'))
  useEffect(() => {
    document.documentElement.classList.toggle('dark', dark)
    localStorage.setItem('theme', dark ? 'dark' : 'light')
  }, [dark])
  return [dark, setDark] as const
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null)
  const [status, setStatus] = useState<Status>('loading')
  const [backend, setBackend] = useState(() => localStorage.getItem('backend') ?? '')
  const [tab, setTab] = useState('predict')
  const [dark, setDark] = useTheme()

  const check = useCallback(async () => {
    try {
      const next = await api.health()
      setHealth(next)
      setStatus('online')
      setBackend((current) => (current && current in next.backends ? current : next.default_backend))
    } catch {
      setStatus('offline')
    }
  }, [])

  useEffect(() => {
    void check()
  }, [check])

  useEffect(() => {
    if (status !== 'offline') return
    const timer = window.setInterval(() => void check(), 5000)
    return () => window.clearInterval(timer)
  }, [status, check])

  useEffect(() => {
    if (backend) localStorage.setItem('backend', backend)
  }, [backend])

  const online = status === 'online'
  const backends = health ? sortBackends(Object.keys(health.backends)) : []

  return (
    <TooltipProvider>
      <div className="relative min-h-svh overflow-x-clip">
        <div className="bg-grid pointer-events-none absolute inset-x-0 top-0 h-[28rem] [mask-image:linear-gradient(to_bottom,black,transparent)]" />
        <div className="pointer-events-none absolute top-[-12rem] left-1/2 h-[24rem] w-[48rem] -translate-x-1/2 rounded-full bg-gradient-to-r from-indigo-500/25 via-violet-500/20 to-sky-400/20 blur-3xl" />

        <header className="sticky top-0 z-30 border-b border-border/60 bg-background/70 backdrop-blur-xl">
          <div className="mx-auto flex h-14 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
            <div className="flex items-center gap-2.5">
              <span className="grid size-8 place-items-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-500 text-sm font-bold text-white shadow-sm shadow-indigo-500/30">
                文
              </span>
              <div className="leading-tight">
                <p className="text-sm font-semibold">文风识别</p>
                <p className="hidden text-[11px] text-muted-foreground sm:block">Chinese Text Style Classifier</p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <StatusPill status={status} run={health?.run} />
              <Button variant="ghost" size="icon" onClick={() => setDark(!dark)} aria-label="切换深色模式">
                {dark ? <Sun /> : <Moon />}
              </Button>
            </div>
          </div>
        </header>

        <main className="relative mx-auto max-w-6xl px-4 pt-10 pb-16 sm:px-6 sm:pt-14">
          <section className="mb-10 max-w-2xl space-y-4">
            <span className="inline-flex items-center gap-2 rounded-full border bg-background/70 px-3 py-1 text-xs text-muted-foreground backdrop-blur">
              <span className="flex gap-1">
                {['bg-amber-500', 'bg-sky-500', 'bg-violet-500', 'bg-emerald-500'].map((color) => (
                  <span key={color} className={cn('size-1.5 rounded-full', color)} />
                ))}
              </span>
              MacBERT 微调 · 电商 / 新闻 / 科技 / 口语
            </span>
            <h1 className="text-3xl font-semibold tracking-tight text-balance sm:text-4xl">读出一段中文的文风</h1>
            <p className="text-base text-pretty text-muted-foreground">
              粘贴任意中文，模型判断它更像商品文案、新闻报道、技术文档还是日常口语，并给出每一类的概率。
            </p>
          </section>

          {status === 'offline' && (
            <Alert className="mb-6 border-amber-500/40 bg-amber-500/5">
              <AlertTitle>连不上预测服务</AlertTitle>
              <AlertDescription className="space-y-3">
                <p>先启动后端（模型加载需要几秒），页面会自动重连：</p>
                <pre className="overflow-x-auto rounded-md bg-muted px-3 py-2 font-mono text-xs text-foreground">
                  cd text-style/06-app{'\n'}python api.py
                </pre>
                <Button variant="outline" size="sm" onClick={() => void check()}>
                  <RefreshCw />
                  立即重试
                </Button>
              </AlertDescription>
            </Alert>
          )}

          <Tabs value={tab} onValueChange={setTab} className="gap-6">
            <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
              <TabsList className="h-10 bg-muted/70 p-1 backdrop-blur">
                <TabsTrigger value="predict" className="px-3">
                  <ScanText />
                  单条识别
                </TabsTrigger>
                <TabsTrigger value="batch" className="px-3">
                  <FileStack />
                  批量识别
                </TabsTrigger>
                <TabsTrigger value="models" className="px-3">
                  <BarChart3 />
                  模型表现
                </TabsTrigger>
              </TabsList>

              {tab !== 'models' && backends.length > 0 && (
                <div className="flex items-center gap-2">
                  <span className="text-xs text-muted-foreground">模型</span>
                  <ToggleGroup
                    type="single"
                    variant="outline"
                    size="sm"
                    value={backend}
                    onValueChange={(value) => value && setBackend(value)}
                    className="bg-background/70 backdrop-blur"
                  >
                    {backends.map((name) => (
                      <Tooltip key={name}>
                        <TooltipTrigger asChild>
                          <ToggleGroupItem
                            value={name}
                            className="px-3 aria-checked:border-primary/40 aria-checked:bg-primary/10 aria-checked:text-primary dark:aria-checked:bg-primary/20"
                          >
                            {backendName(name)}
                          </ToggleGroupItem>
                        </TooltipTrigger>
                        <TooltipContent>{health?.backends[name]}</TooltipContent>
                      </Tooltip>
                    ))}
                  </ToggleGroup>
                </div>
              )}
            </div>

            <TabsContent value="predict">
              <PredictPanel health={health} backend={backend} online={online} />
            </TabsContent>
            <TabsContent value="batch">
              <BatchPanel health={health} backend={backend} online={online} />
            </TabsContent>
            <TabsContent value="models">
              <ModelsPanel health={health} online={online} />
            </TabsContent>
          </Tabs>
        </main>

        <footer className="border-t py-6 text-center text-xs text-muted-foreground">
          text-style · 06-app · 模型在本机运行，文本不会上传到别处
        </footer>
      </div>
      <Toaster position="bottom-right" />
    </TooltipProvider>
  )
}

function StatusPill({ status, run }: { status: Status; run?: string }) {
  const text = status === 'online' ? `在线 · ${run}` : status === 'offline' ? '服务未连接' : '连接中'
  return (
    <span className="inline-flex items-center gap-2 rounded-full border bg-background/70 px-2.5 py-1 text-xs text-muted-foreground">
      <span className="relative flex size-2">
        {status === 'online' && <span className="absolute inline-flex size-full animate-ping rounded-full bg-emerald-400 opacity-60" />}
        <span
          className={cn(
            'relative inline-flex size-2 rounded-full',
            status === 'online' ? 'bg-emerald-500' : status === 'offline' ? 'bg-rose-500' : 'bg-amber-400',
          )}
        />
      </span>
      <span className="max-w-40 truncate">{text}</span>
    </span>
  )
}
