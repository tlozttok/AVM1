import type { LogEntry } from './frames'

export type EventTarget = { kind: 'conversation'; path: string } | { kind: 'memory'; ref: string }
export type EventScope = { kind: 'all' } | EventTarget

function record(value: unknown): Record<string, unknown> {
  return value && typeof value === 'object' && !Array.isArray(value) ? value as Record<string, unknown> : {}
}

function text(value: unknown): string | undefined {
  return typeof value === 'string' && value ? value : undefined
}

function parseBranch(value: unknown) {
  const raw = record(value)
  return {
    node: text(raw.node), role: text(raw.role), outcome: text(raw.outcome), reason: text(raw.reason),
    notify: typeof raw.notify === 'number' ? raw.notify : undefined,
  }
}

function parseTarget(value: unknown): EventTarget | undefined {
  const raw = record(value)
  if (raw.kind === 'conversation' && typeof raw.path === 'string') return { kind: raw.kind, path: raw.path }
  if (raw.kind === 'memory' && typeof raw.ref === 'string') return { kind: raw.kind, ref: raw.ref }
}

function parseEvent(entry: LogEntry) {
  const detail = record(entry.detail)
  const rawId = text(detail.event_id)
  const phase = text(detail.phase)
  if (phase !== 'request' && phase !== 'result') return
  const match = rawId?.match(/^evt-(\d+)-(request|result)$/)
  const final = record(detail.final)
  return {
    eventId: rawId ?? entry.id,
    eventNo: match && phase === match[2] ? match[1] : undefined,
    phase,
    operation: text(detail.event_type),
    sourcePath: text(record(detail.source).path),
    target: parseTarget(detail.target),
    branches: Array.isArray(detail.branches) ? detail.branches.map(parseBranch) : [],
    decision: text(final.decision) ?? text(detail.action),
    source: text(final.source),
    reason: text(final.reason),
    error: text(final.error) ?? text(detail.error),
    fallback: final.fallback === true,
    notifications: Array.isArray(detail.notifications) ? detail.notifications.length : undefined,
  }
}

export type ParsedEvent = NonNullable<ReturnType<typeof parseEvent>>
export interface ProjectedEvent {
  id: string
  time: number
  request?: ParsedEvent
  result?: ParsedEvent
}

const matchesScope = (row: ProjectedEvent, scope: EventScope): boolean => {
  if (scope.kind === 'all') return true
  const sides = [row.request, row.result].filter((e): e is ParsedEvent => e !== undefined)
  if (scope.kind === 'conversation') return sides.some(e => e.sourcePath === scope.path || (e.target?.kind === 'conversation' && e.target.path === scope.path))
  return sides.some(e => e.target?.kind === 'memory' && e.target.ref === scope.ref)
}

// 输入已经按 SSE 序号去重。按接收顺序分段，不能用宿主时钟重新排序。
export function projectEvents(entries: readonly LogEntry[], scope: EventScope): ProjectedEvent[] {
  let segment = 0
  const groups = new Map<string, ProjectedEvent[]>()
  const rows: ProjectedEvent[] = []
  for (const entry of entries) {
    if (entry.id.startsWith('gap-')) segment++
    if (entry.kind !== 'event') continue
    const parsed = parseEvent(entry)
    if (!parsed) continue
    const row: ProjectedEvent = { id: entry.id, time: entry.time, [parsed.phase]: parsed }
    rows.push(row)
    if (!parsed.eventNo || !parsed.operation || !parsed.sourcePath) continue
    const key = JSON.stringify([segment, entry.epoch, parsed.eventNo])
    const group = groups.get(key)
    if (group) group.push(row)
    else groups.set(key, [row])
  }
  // 同一编号出现歧义时保留单帧。缺口前的完整配对也需要保留。
  const merged = new Set<ProjectedEvent>()
  for (const group of groups.values()) {
    if (group.length !== 2) continue
    const [first, last] = group
    const { request } = first
    const { result } = last
    if (!request || !result || request.decision === 'reject' || request.decision === 'error') continue
    if (request.operation !== result.operation || request.sourcePath !== result.sourcePath) continue
    last.id = first.id
    last.request = request
    merged.add(first)
  }
  return rows.reverse().filter((row) => !merged.has(row) && matchesScope(row, scope))
}

export function summarizeEventZh({ request, result }: ProjectedEvent): string {
  if (request?.decision === 'reject') return '请求被拒绝'
  if (request?.decision === 'error') return '请求出错'
  if (!result) return request?.decision === 'allow' ? '已放行 · 未观察到结果' : '未观察到结果'
  const committed = result.operation === 'send_instruction' ? '已投递' : '已提交'
  if (result.decision === 'reject') return committed + ' · 通知被拒绝'
  return result.notifications ? `${committed} · 通知 ${result.notifications} 条` : committed
}
