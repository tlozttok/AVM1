import { describe, expect, it } from 'vitest'
import type { LogEntry } from './frames'
import { projectEvents, summarizeEventZh } from './eventRail'

const all = { kind: 'all' } as const
function event(seq: number, phase: 'request' | 'result', fields = {}): LogEntry {
  return {
    id: 'event-' + seq, seq, time: 100 - seq, kind: 'event', text: '',
    detail: {
      event_id: 'evt-42-' + phase, phase, event_type: 'send_instruction',
      source: { path: 'lab.editor' }, target: { kind: 'conversation', path: 'lab.review' },
      final: { decision: 'allow', source: 'original' }, ...fields,
    },
  }
}

const request = event(1, 'request')
const result = event(2, 'result')
const gap = { ...request, id: 'gap-2-4', kind: 'note' } as const

describe('事件右栏', () => {
  it('分支丢弃副本，最终放行后拒绝通知，投递仍然提交', () => {
    const rows = projectEvents([
      event(1, 'request', { branches: [{ outcome: 'drop' }] }),
      event(2, 'result', { branches: [{ notify: 2 }], final: { decision: 'reject' } }),
    ], all)
    expect(rows).toHaveLength(1)
    expect(rows[0].id).toBe(request.id)
    expect(rows[0].result?.branches[0].notify).toBe(2)
    expect(summarizeEventZh(rows[0])).toBe('已投递 · 通知被拒绝')
  })

  it('按两端路径精确匹配，多播按目标分别显示，不推断通知对象', () => {
    const entries = [request, result, event(3, 'request', {
      event_id: 'evt-43-request', target: { kind: 'conversation', path: 'lab.archive' },
      final: { decision: 'reject', reason: '暂停归档' },
    })]
    const rows = (path: string) => projectEvents(entries, { kind: 'conversation', path })
    expect(rows('lab.editor')).toHaveLength(2)
    expect(rows('lab.review')).toHaveLength(1)
    expect(rows('lab')).toHaveLength(0)
    expect(summarizeEventZh(rows('lab.archive')[0])).toBe('请求被拒绝')
    expect(summarizeEventZh(rows('lab.editor')[0])).toBe('请求被拒绝')
    expect(projectEvents([event(4, 'result', { notifications: ['lab.audit'] })],
      { kind: 'conversation', path: 'lab.audit' })).toHaveLength(0)
  })

  it('先关联再过滤，创建对话前后目标类型可以改变', () => {
    const op = { event_type: 'create_cmd' }
    const entries = [
      event(1, 'request', { ...op, target: { kind: 'memory', ref: '$MEM.programs.test' } }),
      event(2, 'result', op),
    ]
    expect(projectEvents(entries, { kind: 'memory', ref: '$MEM.programs.test' })[0].result).toBeDefined()
    expect(projectEvents(entries, { kind: 'memory', ref: '$MEM.programs' })).toHaveLength(0)
    expect(projectEvents(entries, { kind: 'conversation', path: 'lab.review' })[0].request).toBeDefined()
  })

  it('断线、缺口、逆序、标识冲突、格式异常或来源不同均不合并', () => {
    for (const entries of [
      [request, gap, result], [request, { ...result, epoch: 2 }], [result, request],
      [request, result, event(3, 'result')], [request, event(2, 'request'), event(3, 'result')],
      [request, event(2, 'result', { source: { path: 'other' } })],
      [request, event(2, 'result', { event_type: 'other' })],
      [request, event(2, 'result', { event_id: 'other' })],
    ]) {
      const rows = projectEvents(entries, all)
      expect(rows).toHaveLength(entries.filter((e) => e.kind === 'event').length)
      expect(rows.every((r) => !r.request || !r.result)).toBe(true)
    }
    expect(projectEvents([request, result, gap], all)).toHaveLength(1)
  })

  it('孤立帧、回退和非事件数据分别处理', () => {
    const entries = [event(1, 'request', {
      final: { decision: 'allow', source: 'original', fallback: true, error: '失效' },
    }), gap, result, { ...result, kind: 'tool_result' as const }]
    const rows = projectEvents(entries, all)
    expect(rows).toHaveLength(2)
    expect(rows[0].request).toBeUndefined()
    expect(rows[1].request).toMatchObject({ fallback: true, error: '失效' })
    expect(summarizeEventZh(rows[1])).toContain('未观察到结果')
  })
})
