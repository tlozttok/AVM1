import { useCallback, useEffect, useRef, useState } from 'react'
import { apiGet, describeError } from '../api/client'
import type { EventNodeSummary, ListenersResponse } from '../api/types'

interface EventConfigProps { focusOp?: string }

type Stage = 'request' | 'result'
const STAGES: Stage[] = ['request', 'result']
const STAGE_LABEL: Record<Stage, string> = { request: '请求', result: '结果' }

function NodeTree({ parentRef, branches }: { parentRef: string; branches: Map<string, EventNodeSummary[]> }) {
  const list = branches.get(parentRef)
  if (!list?.length) return null
  return (
    <ul className="er-tree">
      {list.map((n) => (
        <li key={n.ref}>
          <div className="er-line">
            <strong>{n.name ?? n.ref}</strong>
            <span className={n.enabled ? 'er-muted' : 'er-warn'}>{n.role} · {n.enabled ? '启用' : '停用'}</span>
          </div>
          {n.name && <div className="mono er-muted">{n.ref}</div>}
          {n.handler_ref && <div className="mono">{n.handler_ref}</div>}
          <NodeTree parentRef={n.ref} branches={branches} />
        </li>
      ))}
    </ul>
  )
}

function Configuration({ data, focusOp }: { data: ListenersResponse; focusOp?: string }) {
  const ops = new Set([...data.roots, ...data.finalizers].map((item) => item.op))
  const branches = new Map<string, EventNodeSummary[]>()
  for (const node of data.nodes ?? []) {
    const parent = node.parent ?? node.root
    const list = branches.get(parent)
    if (list) list.push(node)
    else branches.set(parent, [node])
  }
  for (const list of branches.values()) list.sort((a, b) => (a.order ?? 0) - (b.order ?? 0))
  const ordered = Array.from(ops).sort((a, b) => Number(b === focusOp) - Number(a === focusOp))
  return (
    <div className="er-scroll">
      {focusOp && !ops.has(focusOp) && <div className="er-notice">未找到 {focusOp} 的可见配置</div>}
      {!ops.size && <div className="er-empty">暂无可见配置</div>}
      {ordered.map((op) => {
        const roots = data.roots.filter((r) => r.op === op)
        const finals = data.finalizers.filter((f) => f.op === op)
        const configured = finals.length > 0 || roots.some((r) => branches.has(r.ref))
        return (
          <details key={op} open={op === focusOp || configured}>
            <summary>
              <strong className="mono">{op}</strong>
              {op === focusOp && <span className="er-focus">当前</span>}
              {!configured && <span className="er-muted"> · 默认</span>}
            </summary>
            {STAGES.map((stage) => {
              const root = roots.find((r) => r.stage === stage)
              const handlers = finals.filter((f) => f.phase === stage)
              return (
                <section key={stage} className="er-side">
                  <div className="er-line">
                    <strong>{STAGE_LABEL[stage]}</strong>
                    <span className="mono er-muted">{root?.ref ?? '入口不可见'}</span>
                  </div>
                  {root && <NodeTree parentRef={root.ref} branches={branches} />}
                  <div className="er-line">
                    <span>最终处理器</span>
                    {!handlers.length && root && <span className="mono er-muted">original</span>}
                  </div>
                  {handlers.map((f) => (
                    <div key={f.ref} className="er-fin">
                      {f.target && <div>收件人 <span className="mono">{f.target}</span></div>}
                      <div className="mono">{f.ref} · {f.handler_ref ?? 'original'}</div>
                    </div>
                  ))}
                </section>
              )
            })}
          </details>
        )
      })}
    </div>
  )
}

export default function EventConfig({ focusOp }: EventConfigProps) {
  const [data, setData] = useState<ListenersResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [updatedAt, setUpdatedAt] = useState<Date | null>(null)
  const seq = useRef(0)

  const load = useCallback(async () => {
    const id = ++seq.current
    setLoading(true)
    setError(null)
    try {
      const next = await apiGet<ListenersResponse>('/api/listeners')
      if (seq.current !== id) return
      setData(next)
      setUpdatedAt(new Date())
    } catch (err) {
      if (seq.current !== id) return
      setError(describeError(err))
    } finally {
      if (seq.current === id) setLoading(false)
    }
  }, [])

  useEffect(() => {
    void load()
    return () => { seq.current += 1 }
  }, [load])

  return (
    <section className="er-panel" aria-busy={loading}>
      <header className="er-head">
        <span>只读 · {updatedAt ? `读取于 ${updatedAt.toLocaleTimeString('zh-CN')}` : '尚未读取'}</span>
        <button type="button" onClick={() => void load()} disabled={loading}>{loading ? '读取中…' : '刷新'}</button>
      </header>
      {error && <div className="er-notice er-error" role="alert">读取失败 · {error}{data && '（保留上次数据）'}</div>}
      {data && <Configuration data={data} focusOp={focusOp} />}
    </section>
  )
}
