import type { ConversationBrief } from '../api/types'

/**
 * 对话空间树：把 `/api/state` 里的对话摘要按规范路径投影成空间树。
 *
 * 树的层级来自对话的归属空间，不来自 `parent`（创建关系）。空间不保存节点，
 * 中间空间由成员路径的前缀合成；根空间的路径是空串。
 */
export interface ConversationTreeSpace {
  /** 空间本段的名字；根空间没有名字。 */
  name: string | null
  /** 空间完整路径（点号连接）；根空间为空串。 */
  path: string
  /** 直接子空间，按名字排序。 */
  spaces: ConversationTreeSpace[]
  /** 直接成员，按局部名排序。 */
  members: ConversationBrief[]
}

/** 对话在空间里的局部名：规范路径的最后一段。 */
export function memberNameOf(conv: ConversationBrief): string {
  const parts = conv.path ? conv.path.split('.') : []
  if (parts.length > 0) return parts[parts.length - 1]
  return conv.identity || conv.uid
}

export function buildConversationTree(
  conversations: ConversationBrief[],
): ConversationTreeSpace {
  const root: ConversationTreeSpace = { name: null, path: '', spaces: [], members: [] }
  const byPath = new Map<string, ConversationTreeSpace>([['', root]])

  const ensureSpace = (segments: string[]): ConversationTreeSpace => {
    let current = root
    for (let index = 0; index < segments.length; index += 1) {
      const path = segments.slice(0, index + 1).join('.')
      let child = byPath.get(path)
      if (child === undefined) {
        child = { name: segments[index], path, spaces: [], members: [] }
        byPath.set(path, child)
        current.spaces.push(child)
      }
      current = child
    }
    return current
  }

  for (const conv of conversations) {
    const parts = conv.path ? conv.path.split('.') : []
    const home = parts.slice(0, -1)
    ensureSpace(home).members.push(conv)
  }

  const sortSpace = (space: ConversationTreeSpace): void => {
    space.spaces.sort((a, b) => (a.name ?? '').localeCompare(b.name ?? ''))
    space.members.sort(
      (a, b) =>
        memberNameOf(a).localeCompare(memberNameOf(b)) || a.path.localeCompare(b.path),
    )
    for (const child of space.spaces) sortSpace(child)
  }
  sortSpace(root)
  return root
}
