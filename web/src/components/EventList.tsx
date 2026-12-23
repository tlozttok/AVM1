import { useMemo, useRef, useState } from 'react'
import type { LogEntry } from '../lib/frames'
import { projectEvents, summarizeEventZh } from '../lib/eventRail'
import type { EventScope, ParsedEvent, ProjectedEvent } from '../lib/eventRail'

interface EventListProps {
  entries: LogEntry[]
  scope: EventScope
  onInspect: (op: string) => void
}
interface ManualState {
  readonly rows: readonly ProjectedEvent[]
  readonly expandedId: string | null
  readonly seen: ReadonlySet<string>
}
const signature = (row: ProjectedEvent): string => `${row.id}:${row.result ? 'result' : 'request'}`

const clock = new Intl.DateTimeFormat('zh-CN', { timeStyle: 'medium', hour12: false })
const outcomes: Record<string, string> = {
  drop: '丢弃副本', error: '出错', pass: '通过', skip_access: '跳过 · 访问限制',
  skip_scope: '跳过 · 范围不符', skip_role: '跳过 · 角色不符', result_walk_error: '结果处理出错',
}

function decisionLabel(event: ParsedEvent) {
  if (event.decision === 'reject') return event.phase === 'request' ? '拒绝请求' : '拒绝通知'
  if (event.decision === 'error') return '请求出错'
  if (event.fallback) return '回退至 original'
  if (event.decision !== 'allow') return '未记录'
  const prefix = event.phase === 'request' ? '放行 · ' : ''
  return prefix + (event.source === 'original' ? '采用原值' : `采用 ${event.source ?? '未知来源'}`)
}

function EventSide({ event }: { event: ParsedEvent }) {
  const rejected = event.decision === 'reject' || event.decision === 'error'
  return (
    <section className="er-side">
      <div className="er-line">
        <strong>{event.phase === 'request' ? '请求' : '结果'}</strong>
        <span className="mono er-muted">{event.eventId}</span>
      </div>
      {event.branches.length > 0 && (
        <ul className="er-tree">
          {event.branches.map((b, i) => (
            <li key={i}>
              <div className="er-line">
                <span className="mono">{b.node ?? '分支'} · {b.role}</span>
                <span className={b.reason ? 'er-warn' : 'er-muted'}>
                  {b.notify !== undefined ? `候选通知 ${b.notify} 条` : outcomes[b.outcome ?? ''] ?? b.outcome}
                </span>
              </div>
              {b.reason && <div className="er-warn">{b.reason}</div>}
            </li>
          ))}
        </ul>
      )}
      <div className="er-line">
        <span>最终决定</span>
        <span className={event.fallback || rejected ? 'er-warn' : 'er-ok'}>{decisionLabel(event)}</span>
      </div>
      {event.reason && <div className="er-warn">{event.reason}</div>}
      {event.error && !event.reason && <div className="er-error">{event.error}</div>}
    </section>
  )
}

function route(row: ProjectedEvent, scope: EventScope) {
  const event = row.request ?? row.result
  const target = row.result?.target ?? row.request?.target
  const dest = target?.kind === 'conversation' ? target.path : target?.ref
  if (scope.kind === 'conversation') {
    if (event?.sourcePath === scope.path) return dest ? `发起 → ${dest}` : '发起'
    return `目标 · 来自 ${event?.sourcePath ?? '未知路径'}`
  }
  return [event?.sourcePath, dest].filter(Boolean).join(' → ')
}

export default function EventList({ entries, scope, onInspect }: EventListProps) {
  const liveRows = useMemo(() => projectEvents(entries, scope), [entries, scope])
  const scroll = useRef<HTMLOListElement>(null)
  const [manual, setManual] = useState<ManualState | null>(null)
  const rows = manual ? manual.rows : liveRows
  const expandedId = manual ? manual.expandedId : liveRows[0]?.id ?? null
  const newCount = manual ? liveRows.filter((row) => !manual.seen.has(signature(row))).length : 0
  function inspect(row: ProjectedEvent) {
    const next = expandedId === row.id ? null : row.id
    setManual({ rows, expandedId: next, seen: manual?.seen ?? new Set(rows.map(signature)) })
  }

  if (!rows.length) {
    return <div className="er-empty">{scope.kind === 'memory'
      ? '近期未观察到直接指向该引用的事件'
      : '近期未观察到相关事件'}</div>
  }
  return (
    <section className="er-panel" aria-label="事件列表">
      {manual && <header className="er-head">
        <span>暂停跟随 · {newCount} 条更新</span>
        <button type="button" onClick={() => { setManual(null); scroll.current?.scrollTo(0, 0) }}>回到最新</button>
      </header>}
      <ol className="er-scroll er-list" ref={scroll}>
        {rows.map((row) => {
          const open = row.id === expandedId
          const op = row.request?.operation ?? row.result?.operation
          return (
            <li key={row.id}>
              <button type="button" className="er-row-head" aria-expanded={open} onClick={() => inspect(row)}>
                <span className="er-line">
                  <strong className="mono">{open ? '▾' : '▸'} {op ?? '未知指令'}</strong>
                  <time className="er-muted">{clock.format(row.time * 1000)}</time>
                </span>
                <span className="er-line">
                  <span className="mono">{route(row, scope)}</span>
                  <span className={row.result ? 'er-ok' : 'er-warn'}>{summarizeEventZh(row)}</span>
                </span>
              </button>
              {open && (
                <div className="er-detail">
                  {row.request ? <EventSide event={row.request} /> : <div className="er-notice er-warn">未观察到请求</div>}
                  {row.result && <EventSide event={row.result} />}
                  {op && <button type="button" className="link" onClick={() => onInspect(op)}>查看当前配置</button>}
                </div>
              )}
            </li>
          )
        })}
      </ol>
    </section>
  )
}
