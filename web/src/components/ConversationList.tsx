import { useMemo, useState } from 'react'
import type { ReactElement } from 'react'
import type { ConversationBrief } from '../api/types'
import {
  buildConversationTree,
  memberNameOf,
  type ConversationTreeSpace,
} from '../lib/conversationTree'

const STATUS_LABEL: Record<string, string> = {
  active: '活跃',
  ready: '就绪',
  dormant: '休眠',
  finished: '结束',
  unknown: '未知',
}

type TreeChild =
  | { kind: 'space'; name: string; space: ConversationTreeSpace }
  | { kind: 'member'; name: string; member: ConversationBrief }

function childrenOf(space: ConversationTreeSpace): TreeChild[] {
  const children: TreeChild[] = [
    ...space.spaces.map((child) => ({
      kind: 'space' as const,
      name: child.name ?? '',
      space: child,
    })),
    ...space.members.map((member) => ({
      kind: 'member' as const,
      name: memberNameOf(member),
      member,
    })),
  ]
  children.sort((a, b) => a.name.localeCompare(b.name))
  return children
}

interface Props {
  /** 已排除面板对话（操作员通道，不属于 guest 世界）。 */
  conversations: ConversationBrief[]
  selectedCid: string | null
  activeCid: string | null
  onSelect: (uid: string) => void
  onCopyCid: (value: string) => void
}

/**
 * 资源栏对话树：按对话的归属空间投影出空间与成员。
 *
 * 层级来自命名空间路径（`a.b.c`），不来自 `create_cmd` 的创建关系；空间不保存
 * 节点，只由活对话的路径投影。空间默认展开，折叠只记在操作员这一侧。
 */
export default function ConversationList({
  conversations,
  selectedCid,
  activeCid,
  onSelect,
  onCopyCid,
}: Props) {
  const tree = useMemo(() => buildConversationTree(conversations), [conversations])
  const byUid = useMemo(
    () => new Map(conversations.map((conv) => [conv.uid, conv])),
    [conversations],
  )
  const [collapsed, setCollapsed] = useState<Set<string>>(() => new Set())

  const toggle = (path: string) => {
    setCollapsed((prev) => {
      const next = new Set(prev)
      if (next.has(path)) next.delete(path)
      else next.add(path)
      return next
    })
  }

  const renderMember = (conv: ConversationBrief, depth: number): ReactElement => {
    const status = conv.uid === activeCid ? 'active' : conv.status
    const member = memberNameOf(conv)
    const alias = conv.name && conv.name !== member ? conv.name : null
    const parent = conv.parent === null ? null : byUid.get(conv.parent) ?? null
    return (
      <div
        key={conv.uid}
        className={`rail-row${conv.uid === selectedCid ? ' selected' : ''}`}
        data-testid={`conversation-item-${conv.uid}`}
        style={{ paddingLeft: 10 + depth * 12 }}
        onClick={() => onSelect(conv.uid)}
        title={`${conv.path}${alias ? ` · ${alias}` : ''} · ${conv.is_python ? '程序对话' : 'LLM 对话'}${parent ? ` · 由 ${parent.path} 创建` : ''}`}
      >
        <span className="conv-twist conv-twist-empty">·</span>
        <span className={`conv-dot is-${status}`} />
        <span className="rail-name">{alias ?? member}</span>
        {alias !== null ? (
          <span className="rail-path mono" title={`局部名 ${member}`}>
            {member}
          </span>
        ) : null}
        {conv.is_python ? (
          <span className="conv-kind" title="程序对话（Python）">
            程序
          </span>
        ) : null}
        <span className="rail-meta">{STATUS_LABEL[status] ?? status}</span>
        <button
          type="button"
          className="rail-copy"
          title={`复制路径 ${conv.path}`}
          onClick={(event) => {
            event.stopPropagation()
            onCopyCid(conv.path)
          }}
        >
          ⧉
        </button>
      </div>
    )
  }

  const renderSpace = (space: ConversationTreeSpace, depth: number): ReactElement => {
    const children = childrenOf(space)
    const hasChildren = children.length > 0
    const isOpen = !collapsed.has(space.path)
    return (
      <div key={`space:${space.path}`} className="conv-node">
        <div
          className="rail-row conv-space"
          data-testid="conversation-space"
          data-space-path={space.path}
          style={{ paddingLeft: 10 + depth * 12 }}
          onClick={() => {
            if (hasChildren) toggle(space.path)
          }}
          aria-expanded={hasChildren ? isOpen : undefined}
          title={space.path ? `空间 ${space.path}` : '根空间'}
        >
          {hasChildren ? (
            <button
              type="button"
              className="conv-twist"
              aria-label={isOpen ? '收起' : '展开'}
              onClick={(event) => {
                event.stopPropagation()
                toggle(space.path)
              }}
            >
              {isOpen ? '▾' : '▸'}
            </button>
          ) : (
            <span className="conv-twist conv-twist-empty">·</span>
          )}
          <span className="rail-name mono">{space.name ?? '(根)'}</span>
        </div>
        {hasChildren && isOpen
          ? children.map((child) =>
              child.kind === 'space'
                ? renderSpace(child.space, depth + 1)
                : renderMember(child.member, depth + 1),
            )
          : null}
      </div>
    )
  }

  return (
    <div className="rail-block rail-convs">
      <div className="rail-head">
        对话 <span className="rail-count" data-testid="conversation-count">{conversations.length}</span>
      </div>
      <div className="rail-scroll" data-testid="conversation-list">
        {conversations.length === 0 ? (
          <div className="rail-empty">没有对话</div>
        ) : (
          renderSpace(tree, 0)
        )}
      </div>
    </div>
  )
}
