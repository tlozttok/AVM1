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
          {data ? `${data.roots.length} 个事件根 · ${data.finalizers.length} 个最终处理器` : '读取中'}
        </span>
        <button type="button" className="link" data-testid="listener-refresh" onClick={() => void load()}>
          刷新
        </button>
      </div>
      <div className="pane-body listener-body">
        {error ? <div className="hint error" data-testid="listener-error">{error}</div> : null}
        {data && data.roots.length === 0 && data.finalizers.length === 0 ? (
          <div className="muted small">当前没有可用的事件入口或最终处理器。</div>
        ) : null}
        {data?.roots.map((root) => (
          <div className="listener-row" key={root.ref} data-testid="listener-row">
            <div className="listener-summary">
              <span className="mono">{root.ref}</span>
              <span>{root.stage}</span>
              <span>{root.roles.join(' / ')}</span>
            </div>
          </div>
        ))}
        {data?.finalizers?.length ? (
          <div className="muted small">最终处理器：{data.finalizers.map((item) => `${item.op}.${item.phase}${item.target ? `@${item.target}` : ''} → ${item.handler_ref ?? 'original'}`).join('；')}</div>
        ) : null}
        {data ? (
          <div className="muted small">
            最终处理器通过对话内的 listen_event（query / apply / final）管理；此面板只读。
          </div>
        ) : null}
      </div>
    </section>
  )
}
