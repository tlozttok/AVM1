import { expect, test } from '@playwright/test'

test('事件栏跟随收件路径和内存引用，配置按需读取，窄屏可收起', async ({ page }) => {
  let reads = 0
  page.on('request', (req) => {
    if (new URL(req.url()).pathname === '/api/listeners') reads++
  })
  await page.goto('/')
  const rail = page.getByTestId('event-rail')
  await expect(rail).toBeVisible()
  await expect(rail).toContainText('对话路径')
  await expect(page.getByTestId('topbar-status')).toContainText('空闲')
  await page.getByTestId('command-input').fill('event-check')
  await page.getByTestId('command-input').press('Enter')
  await expect(page.getByTestId('command-transcript')).toContainText('shell 收到：event-check')
  await expect(rail).toContainText('send_instruction')
  await expect(rail).toContainText('已投递')
  const tree = page.getByTestId('memory-tree')
  await tree.locator('[data-ref="$MEM.state"] .mem-twist').click()
  await tree.locator('[data-ref="$MEM.state.tick"]').click()
  await expect(rail).toContainText('$MEM.state.tick')
  await expect(rail).not.toContainText('send_instruction')
  await expect(rail).toContainText('memory_write')
  expect(reads).toBe(0)
  await rail.getByRole('button', { name: '查看当前配置' }).first().click()
  await expect(rail.getByText('audit', { exact: true }).first()).toBeVisible()
  await expect(rail).toContainText('final:')
  const before = reads
  await rail.getByRole('button', { name: '刷新' }).click()
  await expect.poll(() => reads).toBeGreaterThan(before)
  await rail.getByRole('button', { name: '最近事件' }).click()
  await expect(rail.getByText('$MEM.state.tick').first()).toBeVisible()
  await page.setViewportSize({ width: 1024, height: 720 })
  await expect(rail).toBeHidden()
  const bench = page.getByTestId('workbench')
  const width = await bench.evaluate((el) => el.clientWidth)
  await page.getByTestId('toggle-events').click()
  await expect(rail).toBeVisible()
  expect(await bench.evaluate((el) => el.clientWidth)).toBe(width)
  await rail.getByRole('button', { name: '收起', exact: true }).click()
  await expect(rail).toBeHidden()
})

test('分支丢弃、提交与通知拒绝分开显示，配置树按父节点缩进', async ({ page }) => {
  const state = await (await page.request.get('/api/state')).json()
  const shell = state.conversations.find((c: { name: string }) => c.name === 'shell')
  const op = 'send_instruction'
  const target = 'services.' + 'review'.repeat(24)
  const data = ['request', 'result'].map((phase, index) => {
    const request = phase === 'request'
    const event = {
      event_id: 'evt-42-' + phase, event_type: op, phase,
      source: { path: shell.path }, target: { kind: 'conversation', path: target },
      branches: request
        ? [{ node: 'listener:7', role: 'process', outcome: 'drop' }]
        : [{ node: 'listener:9', role: 'observe', outcome: 'pass', notify: 2 }],
      final: request ? { decision: 'allow', source: 'original' } : { decision: 'reject' },
    }
    return { type: 'event', entry: { kind: 'event', seq: index + 1, time: 1000, data: event } }
  })
  await page.route('**/api/events', (route) => route.fulfill({
    contentType: 'text/event-stream', body: data.map((d) => 'data: ' + JSON.stringify(d) + '\n\n').join(''),
  }))
  const root = op + '.request'
  await page.route('**/api/listeners', (route) => route.fulfill({ json: {
    roots: [{ ref: root, op, stage: 'request', roles: ['bus', 'process'] }],
    nodes: [
      { root, parent: root, ref: 'listener:6', role: 'bus', name: '入口', enabled: true },
      { root, parent: 'listener:6', ref: 'listener:7', role: 'process', name: '检查', enabled: true },
    ],
    finalizers: [{ op, phase: 'request', ref: 'final:1', target, handler_ref: '$MEM.check' }],
  } }))
  await page.goto('/')
  const rail = page.getByTestId('event-rail')
  await expect(rail).toContainText('已投递 · 通知被拒绝')
  await expect(rail).toContainText('丢弃副本')
  await expect(rail).toContainText('候选通知 2 条')
  await rail.getByRole('button', { name: /send_instruction/ }).click()
  await expect(rail).toContainText('暂停跟随')
  await rail.getByRole('button', { name: '回到最新' }).click()
  await rail.getByRole('button', { name: '查看当前配置' }).click()
  await expect(rail.locator('details[open] li li')).toContainText('检查')
  await expect(rail).toContainText('收件人 ' + target)
  const config = rail.locator('section[aria-busy] .er-scroll')
  expect(await config.evaluate((el) => el.scrollWidth <= el.clientWidth)).toBe(true)
})
