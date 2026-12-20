import { describe, expect, it } from 'vitest'
import type { ConversationBrief, DispatchRecord, State } from '../api/types'
import { deriveSystemStatus } from './systemStatus'

function state(overrides: Partial<State> = {}): State {
  const base: State = {
    running: true,
    schedule: {
      active_uid: null,
      ready: [],
      dormant: [],
      finished: [],
      instruction_budget: 100,
      activation_instructions: 0,
      panel_uid: 'panel',
    },
    conversations: [],
    panel: { uid: 'panel', active: false, messages: 0, channel: { next_seq: 1, buffered: 0, dropped: 0, pending_actions: 0 } },
    interrupts: { vectors: {}, pending: [], last_dispatch: [] },
    mask: { memory: [], devices: [] },
    snapshots: 0,
    lifecycle: 'running',
    paused: false,
  }
  return { ...base, ...overrides }
}

function conv(uid: string, name: string, path = name): ConversationBrief {
  return {
    uid,
    path,
    identity: name,
    name,
    status: 'dormant',
    is_python: true,
    is_sub: false,
    is_root: true,
    parent: null,
    messages: 1,
  }
}

function dispatch(type: string, target: string): DispatchRecord {
  return { type, target, action: 'switch' }
}

describe('deriveSystemStatus', () => {
  it('连接中与已停止、关机中', () => {
    expect(deriveSystemStatus(null, []).phase).toBe('connecting')
    expect(deriveSystemStatus(state({ running: false, lifecycle: 'stopped' }), []).phase).toBe('stopped')
    expect(deriveSystemStatus(state({ lifecycle: 'stopping' }), []).phase).toBe('stopping')
  })

  it('API 暂停优先于调度状态', () => {
    const status = deriveSystemStatus(
      state({ paused: true, pause_category: '余额不足', schedule: { ...state().schedule, active_uid: 'u1-3' } }),
      [conv('u1-3', 'clock_a', '~member-3')],
    )
    expect(status.phase).toBe('api-paused')
    expect(status.label).toContain('余额不足')
    expect(status.canOperate).toBe(false)
  })

  it('面板占执行权：operator 派发 = 操作员接管，idle 派发 = 空闲', () => {
    const paused = deriveSystemStatus(
      state({ schedule: { ...state().schedule, active_uid: 'panel' }, interrupts: { vectors: {}, pending: [], last_dispatch: [dispatch('operator', 'panel')] } }),
      [],
    )
    expect(paused.phase).toBe('operator')
    expect(paused.canOperate).toBe(true)

    const idle = deriveSystemStatus(
      state({ schedule: { ...state().schedule, active_uid: 'panel' }, interrupts: { vectors: {}, pending: [], last_dispatch: [dispatch('idle', 'panel')] } }),
      [],
    )
    expect(idle.phase).toBe('idle')
  })

  it('运行中只报 guest 活跃对话的身份', () => {
    const status = deriveSystemStatus(
      state({ schedule: { ...state().schedule, active_uid: 'u1-3' }, interrupts: { vectors: {}, pending: [], last_dispatch: [dispatch('idle', 'panel')] } }),
      [conv('u1-3', 'clock_a', '~member-3')],
    )
    expect(status.phase).toBe('running')
    expect(status.label).toBe('运行中')
    expect(status.activeLabel).toBe('clock_a（~member-3）')
  })
})
