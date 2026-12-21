/**
 * 后端契约类型。形状对着 `avm/console.py` 的实现抄，不发明后端没有的字段。
 * 端点总表与响应形状见 docs/private/Agents/implemented/report-console-backend-2026-10-06.md。
 */

export type ConvStatus = 'active' | 'ready' | 'dormant' | 'finished' | 'unknown'

export interface Schedule {
  active_uid: string | null
  ready: string[]
  dormant: string[]
  finished: string[]
  instruction_budget: number
  activation_instructions: number
  panel_uid: string
}

export interface ConversationBrief {
  uid: string
  path: string
  identity: string
  name: string | null
  status: ConvStatus
  is_python: boolean
  is_sub: boolean
  is_root: boolean
  parent: string | null
  messages: number
}

export interface Message {
  role: string
  content: string | null
  tool_calls: unknown
  tool_call_id: string | null
}

export interface ConversationDetail extends ConversationBrief {
  history: Message[]
  user_batch: {
    user_contents: string[]
    tool_responses: { content: string; tool_call_id: string }[]
  }
  metadata: Record<string, unknown>
  para_ref: string
}

export interface ChannelStatus {
  next_seq: number
  buffered: number
  dropped: number
  pending_actions: number
}

export interface PanelState {
  uid: string
  active: boolean
  messages: number
  channel: ChannelStatus
}

/** 中断派发记录：三种 action，见后端说明。 */
export interface DispatchRecord {
  type: string
  action: 'switch' | 'noop' | 'dropped'
  target?: string
  preempted?: string | null
  reason?: string
  payload?: unknown
}

export interface InterruptsState {
  vectors: Record<string, string>
  pending: string[]
  last_dispatch: DispatchRecord[]
}

export interface MaskState {
  memory: string[]
  devices: string[]
}

/** 操作面板：本次启动的恢复摘要（`/api/state.recovery`）。 */
export interface RecoveryState {
  source: 'cold' | 'snapshot'
  snapshot_seq: number | null
  replayed: number
  restored: Record<string, number>
  warnings: string[]
}

export interface IoStreamStatus {
  next_seq: number
  buffered: number
  dropped: number
}

export interface IoStatus {
  input: IoStreamStatus
  output: IoStreamStatus
}

/** `GET /api/io/stream` 的一条输出记录：seq 单调递增，重连用 after 续读。 */
export interface IOEntry {
  seq: number
  time: number
  kind: string
  source: string | null
  target: string | null
  text: string
  meta: Record<string, unknown>
}

/** 单客户端准入：本宿主当前席位状态（`/api/state.client`）。 */
export interface ClientState {
  single_client: boolean
  held: boolean
  client_id: string | null
  since: number | null
  lease_seconds: number
}

export interface State {
  running: boolean
  schedule: Schedule
  conversations: ConversationBrief[]
  panel: PanelState
  interrupts: InterruptsState
  mask: MaskState
  snapshots: number
  // 操作面板后端新增；可选是为了兼容不提供这些字段的旧后端 / e2e mock
  lifecycle?: string
  /** 内核 API 暂停（余额不足 / 重试超限）；恢复走 `POST /api/system/resume`。 */
  paused?: boolean
  pause_reason?: string | null
  pause_category?: string | null
  recovery?: RecoveryState
  io?: IoStatus
  force_stop_after?: number
  force_stop_remaining?: number
  client?: ClientState
}

/** `/api/memory` 的节点：dict / list / str / device / link 五种 kind。 */
export interface DictNode {
  kind: 'dict'
  metadata: unknown
  ctrl: Record<string, unknown> | null
  children: Record<string, MemoryNode>
}

export interface ListNode {
  kind: 'list'
  metadata: unknown
  ctrl: Record<string, unknown> | null
  children: MemoryNode[]
}

export interface DeviceNode {
  kind: 'device'
  type: string
  mount: string
  pretend_as_type: string | null
  preview: string | null
  error?: string
}

/**
 * 链接节点：树里的一个键，寻址遇到它就进入 target（`$MEM` 地址或设备标识符）。
 *
 * 面板看到的是树本身，所以这里不跟随：没有 children。设备挂载点也是链接节点，
 * 它们在左栏由设备行（`GET /api/devices`）呈现，不再重复画一行。
 */
export interface LinkNode {
  kind: 'link'
  target: string
  metadata: unknown
  ctrl: Record<string, unknown> | null
}

/** str 叶子：正文 + ctrl（`/api/memory` 与 dict/list/link 一样显式导出）。 */
export interface StrNode {
  kind: 'str'
  metadata: null
  ctrl: Record<string, unknown> | null
  value: string
}

export type MemoryNode = DictNode | ListNode | DeviceNode | LinkNode | StrNode

export interface MemoryResponse {
  ref: string
  node: MemoryNode
}

export interface DeviceAction {
  index: number
  name: string | null
  description: string | null
  parameters: unknown
  callable: boolean
}

export interface DeviceInfo {
  mount: string
  type: string
  description: DeviceNode
  actions: DeviceAction[]
  error: string | null
}

export interface ActionLogEntry {
  mount: string
  index: number
  name: string | null
  arguments: Record<string, unknown>
  result: unknown
  error: string | null
  time: number
}

export interface DevicesResponse {
  devices: DeviceInfo[]
  action_log: ActionLogEntry[]
}

export interface EventRootSummary {
  ref: string
  op: string
  stage: 'request' | 'result'
  roles: string[]
  attach?: string
  access?: Record<string, unknown>
  [key: string]: unknown
}

export interface FinalizerSummary {
  ref: string
  phase: 'request' | 'result'
  op: string
  target?: string
  handler_ref: string | null
  params: Record<string, unknown>
  imports: string[]
}

export interface EventNodeSummary {
  ref: string
  root: string
  path: string | null
  parent?: string | null
  name: string | null
  role: string
  enabled: boolean
  order?: number
  handler_ref?: string | null
  params?: Record<string, unknown>
  imports?: string[]
  scope?: Record<string, unknown> | null
  [key: string]: unknown
}

export interface ListenersResponse {
  roots: EventRootSummary[]
  finalizers: FinalizerSummary[]
  nodes?: EventNodeSummary[]
  editable_fields: string[]
}

/** OpenAI function schema：指令表里每条指令带一份，`GET /api/tools` 原样导出。 */
export interface JsonSchemaProp {
  type?: string
  description?: string
  enum?: string[]
  items?: JsonSchemaProp
  anyOf?: JsonSchemaProp[]
  oneOf?: JsonSchemaProp[]
  properties?: Record<string, JsonSchemaProp>
}

export interface ToolDef {
  type: 'function'
  function: {
    name: string
    description?: string
    parameters?: {
      type?: string
      properties?: Record<string, JsonSchemaProp>
      required?: string[]
    }
  }
}

export interface ToolsResponse {
  tools: ToolDef[]
}

/** 一次动作提交的响应。 */
export interface ActionResponse {
  submitted: boolean
  tool: string
  auto_paused: boolean
  known_tool: boolean
  warning: string | null
}

export interface PauseResponse {
  requested: boolean
  pending: string[]
  panel_uid: string
  already_active: boolean
}

/** SSE 帧：schedule 帧没有 entry，其余六种都带递增的 entry.seq。 */
export interface SseEntry {
  seq: number
  kind: string
  data: unknown
  time: number
}

export type SseFrame =
  | { type: 'schedule'; data: Schedule }
  | { type: 'tool_call' | 'tool_result' | 'event' | 'user_message' | 'action_error'; entry: SseEntry }
