import { useCallback, useEffect, useState } from 'react'
import { apiGet, describeError } from '../api/client'
import type { ListenersResponse } from '../api/types'

/**
 * 调试抽屉里的只读事件树面板：`GET /api/listeners`。
 * 事件节点和最终处理器只通过对话里的 listen_event 动作管理；面板只读展示。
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
        事件树与最终处理器（只读）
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
        {data?.nodes?.length ? (
          <div className="listener-section" data-testid="listener-nodes">
            {data.nodes.map((node) => (
              <div className="listener-row" key={node.ref} data-testid="listener-node-row">
                <div className="listener-summary">
                  <span className="mono">{node.ref}</span>
                  <span>{node.role}</span>
                  <span>{node.name ?? '（未命名）'}</span>
                  <span>{node.enabled ? '启用' : '停用'}</span>
                  {node.handler_ref ? <span className="mono">{node.handler_ref}</span> : null}
                </div>
                <div className="muted small">
                  {node.root}{node.path ? ` · ${node.path}` : ''}
                </div>
              </div>
            ))}
          </div>
        ) : null}
        {data?.finalizers?.map((item) => (
          <div className="listener-row" key={item.ref} data-testid="finalizer-row">
            <div className="listener-summary">
              <span className="mono">{item.op}.{item.phase}{item.target ? `@${item.target}` : ''}</span>
              <span>{item.handler_ref ?? 'original'}</span>
              <span className="mono" data-testid="finalizer-ref">{item.ref}</span>
              <button
                type="button"
                className="link small"
                data-testid="finalizer-copy-ref"
                onClick={() => void navigator.clipboard?.writeText(
                  JSON.stringify({ tool: 'listen_event', arguments: { action: 'query', ref: item.ref, log: 10 } }),
                )}
              >
                复制查询 JSON
              </button>
            </div>
            <div className="muted small">
              {item.target ? `收件人 ${item.target} · ` : ''}
              {item.handler_ref ? `参数 ${JSON.stringify(item.params)}` : '默认 original'}
            </div>
          </div>
        ))}
        {data ? (
          <div className="muted small">
            最终处理器通过对话内的 listen_event（query / apply / final）管理；此面板只读。
            复制完整查询 JSON 后，可在「原始动作」页切到原始 JSON 粘贴查看行为日志。
          </div>
        ) : null}
      </div>
    </section>
  )
}
