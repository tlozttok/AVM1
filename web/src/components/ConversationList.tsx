import type { ConversationBrief } from '../api/types'

const STATUS_LABEL: Record<string, string> = {
  active: '活跃',
  ready: '就绪',
  dormant: '休眠',
  finished: '结束',
  unknown: '未知',
}

interface Props {
  /** 已排除面板对话（操作员通道，不属于 guest 世界）。 */
  conversations: ConversationBrief[]
  selectedCid: number | null
  activeCid: number | null
  onSelect: (cid: number) => void
  onCopyCid: (cid: number) => void
}

/**
 * 资源栏对话列表：程序对话 / LLM 对话分组，平铺按 cid 排序。
 *
 * 创建关系（`create_cmd` 的 parent）不画成树——和进程列表一样，父子关系是信息（小字
 * 标出父 cid），不是层级。一条新对话就是一个新行，不缩进、不折叠。
 */
export default function ConversationList({
  conversations,
  selectedCid,
  activeCid,
  onSelect,
  onCopyCid,
}: Props) {
  const byCid = (a: ConversationBrief, b: ConversationBrief): number => a.cid - b.cid
  const groups: [string, ConversationBrief[]][] = [
    ['程序对话', [...conversations.filter((conv) => conv.is_python)].sort(byCid)],
    ['LLM 对话', [...conversations.filter((conv) => !conv.is_python)].sort(byCid)],
  ]

  return (
    <div className="rail-block rail-convs">
      <div className="rail-head">
        对话 <span className="rail-count" data-testid="conversation-count">{conversations.length}</span>
      </div>
      <div className="rail-scroll" data-testid="conversation-list">
        {conversations.length === 0 ? <div className="rail-empty">没有对话</div> : null}
        {groups.map(([label, rows]) =>
          rows.length === 0 ? null : (
            <div key={label}>
              <div className="rail-group">{label}</div>
              {rows.map((conv) => {
                const status = conv.cid === activeCid ? 'active' : conv.status
                const parentCid = conv.parent !== null && conv.parent >= 0 ? conv.parent : null
                return (
                  <div
                    key={conv.cid}
                    className={`rail-row${conv.cid === selectedCid ? ' selected' : ''}`}
                    data-testid={`conversation-item-${conv.cid}`}
                    onClick={() => onSelect(conv.cid)}
                    title={`cid ${conv.cid}${conv.identity ? ` · ${conv.identity}` : ''}${parentCid !== null ? ` · 由 cid ${parentCid} 创建` : ''}`}
                  >
                    <span className={`conv-dot is-${status}`} />
                    <span className="rail-name">{conv.name ?? conv.identity}</span>
                    <span className="rail-cid mono">{conv.cid}</span>
                    {parentCid !== null ? (
                      <span className="rail-parent mono" data-testid="conversation-parent" title={`父对话 cid（创建者）：${parentCid}`}>
                        ←{parentCid}
                      </span>
                    ) : null}
                    <span className="rail-meta">{STATUS_LABEL[status] ?? status}</span>
                    <button
                      type="button"
                      className="rail-copy"
                      title={`复制 cid ${conv.cid}`}
                      onClick={(event) => {
                        event.stopPropagation()
                        onCopyCid(conv.cid)
                      }}
                    >
                      ⧉
                    </button>
                  </div>
                )
              })}
            </div>
          ),
        )}
      </div>
    </div>
  )
}
