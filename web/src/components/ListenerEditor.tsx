import { useCallback, useEffect, useState } from 'react'
import { apiGet, describeError } from '../api/client'
import type { ListenersResponse } from '../api/types'

/**
 * 调试抽屉里的只读事件树面板：`GET /api/listeners`。
 * 节点/策略编辑只通过对话里的 listen_event 动作完成；面板不再发送旧监听器 PATCH。
 */
export default function ListenerEditor() {
  const [data, setData] = useState<ListenersResponse | null>(null)
  const [error, setError] = useState<string | null>(null)

  const load = useCallback(async () => {
    try {
      setData(await apiGet<ListenersResponse>('/api/listeners'))
      setError(null)
    } catch (err) {
      setError(describeError(err))
    }
  }, [])

  useEffect(() => { void load() }, [load])

  return (
    <section className="pane listener-editor" data-testid="listener-editor">
      <div className="pane-title">
        事件树（只读）
        <span className="muted small">
          {data ? `${data.listeners.length} 个节点 · ${Object.keys(data.ports ?? {}).length} 个采用位置` : '读取中'}
        </span>
        <button type="button" className="link" data-testid="listener-refresh" onClick={() => void load()}>
          刷新
        </button>
      </div>
      <div className="pane-body listener-body">
        {error ? <div className="hint error" data-testid="listener-error">{error}</div> : null}
        {data && data.listeners.length === 0 ? (
          <div className="muted small">当前没有事件树节点。</div>
        ) : null}
        {data?.listeners.map((node) => {
          const id = String(node.listener_id ?? '?')
          return (
            <div className="listener-row" key={id} data-testid="listener-row">
              <div className="listener-summary">
                <span className="mono">#{id}</span>
                <span>{String(node.role ?? '')}</span>
                <span className="mono">{String(node.path ?? node.name ?? '（匿名）')}</span>
                <span className="muted">{String(node.owner_uid ?? 'OS')}</span>
                <span className={node.enabled === false ? 'hint warn inline' : 'hint ok inline'}>
                  {node.enabled === false ? '停用' : '启用'}
                </span>
              </div>
            </div>
          )
        })}
        {data?.roots?.length ? (
          <div className="muted small">根来源：{data.roots.map((r) => String(r.ref ?? '')).join('、')}</div>
        ) : null}
        {data ? (
          <div className="muted small">
            采用位置绑定和 OS 策略通过 listen_event（bind / policy）管理；此面板只读。
          </div>
        ) : null}
      </div>
    </section>
  )
}
