import { useMemo, useState } from 'react'
import type { FrameState } from '../lib/frames'
import type { EventScope } from '../lib/eventRail'
import EventList from './EventList'
import EventConfig from './EventConfig'
import '../eventRail.css'

interface Props {
  frames: FrameState
  connected: boolean
  path: string | null
  memoryRef: string | null
  onClose: () => void
}

export default function EventRail({ frames, connected, path, memoryRef, onClose }: Props) {
  const [config, setConfig] = useState(false)
  const [focusOp, setFocusOp] = useState<string>()
  const scope = useMemo<EventScope>(() => {
    if (path !== null) return { kind: 'conversation', path }
    if (memoryRef !== null) return { kind: 'memory', ref: memoryRef }
    return { kind: 'all' }
  }, [path, memoryRef])
  const label = path !== null ? '对话路径' : memoryRef !== null ? '内存引用' : '全局'

  return (
    <aside className="event-rail" data-testid="event-rail" aria-label="事件系统">
      <div className="er-heading">
        <strong>事件系统</strong>
        <span className={connected ? 'er-muted' : 'er-warn'}>{connected ? '● 已连接' : '等待连接'}</span>
        <button type="button" className="link" onClick={onClose}>收起</button>
      </div>
      <div className="er-tabs">
        <button type="button" aria-pressed={!config} onClick={() => { setConfig(false); setFocusOp(undefined) }}>最近事件</button>
        <button type="button" aria-pressed={config} onClick={() => setConfig(true)}>当前配置</button>
      </div>
      <div hidden={config} className="er-recent">
        <div className="er-scope">
          <span>{label}</span><span className="mono">{path ?? memoryRef}</span>
        </div>
        {frames.gaps > 0 && <div className="er-notice er-warn">观察流有 {frames.gaps} 处缺口</div>}
        {frames.entries.length === 0 ? <div className="er-empty">近期未观察到事件</div> : (
          <EventList
            key={label + (path ?? memoryRef ?? '')}
            entries={frames.entries}
            scope={scope}
            onInspect={(op) => { setFocusOp(op); setConfig(true) }}
          />
        )}
      </div>
      {config && <EventConfig focusOp={focusOp} />}
    </aside>
  )
}
