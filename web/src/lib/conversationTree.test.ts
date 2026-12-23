import { describe, expect, it } from 'vitest'
import type { ConversationBrief } from '../api/types'
import { buildConversationTree, memberNameOf } from './conversationTree'

function conv(uid: string, path: string, name: string | null = null): ConversationBrief {
  return {
    uid,
    path,
    identity: name ?? path,
    name,
    status: 'dormant',
    is_python: false,
    is_sub: false,
    is_root: true,
    parent: null,
    messages: 0,
  }
}

describe('buildConversationTree', () => {
  it('空列表只返回根空间', () => {
    const tree = buildConversationTree([])
    expect(tree).toEqual({ name: null, path: '', spaces: [], members: [] })
  })

  it('根成员与嵌套成员按空间路径分开', () => {
    const tree = buildConversationTree([
      conv('u1', 'shell', 'shell'),
      conv('u2', 'svc.workers.0'),
      conv('u3', 'svc.workers.1'),
      conv('u4', 'svc.logger'),
    ])
    expect(tree.members.map((item) => item.uid)).toEqual(['u1'])
    expect(tree.spaces.map((space) => space.name)).toEqual(['svc'])
    const svc = tree.spaces[0]
    expect(svc.members.map((item) => item.uid)).toEqual(['u4'])
    expect(svc.spaces.map((space) => space.name)).toEqual(['workers'])
    expect(svc.spaces[0].members.map((item) => item.uid)).toEqual(['u2', 'u3'])
  })

  it('只有后代的空间也出现在树上，名字按字典序排列', () => {
    const tree = buildConversationTree([
      conv('u1', 'b.c.deep.0'),
      conv('u2', 'a.0'),
      conv('u3', 'b.0'),
    ])
    expect(tree.spaces.map((space) => space.name)).toEqual(['a', 'b'])
    expect(tree.spaces[0].spaces).toEqual([])
    expect(tree.spaces[1].members.map((item) => item.uid)).toEqual(['u3'])
    expect(tree.spaces[1].spaces[0].name).toBe('c')
  })

  it('路径为空时退回身份作为局部名', () => {
    expect(memberNameOf(conv('u1', '', '名字'))).toBe('名字')
  })
})
