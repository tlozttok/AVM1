# townsim — 河岸镇

2026-12-23 · 1_0_0

一个在 AVM 内部运行的小型、有持久状态的社会模拟程序。居民、资源、市场和时间均为虚拟量，不访问真实操作系统，不调用 LLM/网络。可自己玩，也可让其它对话通过明确的命令协议做观察者、研究者、管理者。

## 安装与启动

本包采用现有 pkgrepo 声明式包格式：manifest.json 与 data.json。软件管理器将 data.json 装入 $MEM.home.installed.townsim、用 plm.command 创建 program、为其动态授予应用根 $app。其后向对话投递下列字符串命令；返回 JSON。其权限仅 memory_read / memory_write，user 态，且初始 roots=[]，不具备任何宿主设备权限。

## 玩一局

```text
status
plan lin work
plan qiao work
plan wen buy food 2
advance 1
status
plan qiao build
advance 1
log 2
advance 5
market
inspect wen
```

- status：完整当前日、居民及队列、市场、全镇资源总量（含市场库存）、住房和饥饿人数。
- inspect <lin|qiao|wen>：个人状态及待执行动作。
- plan <id> <work|rest|build>：安排下一日唯一动作。
- plan <id> <buy|sell> <food|wood> <1..10>：市场交易，库存/资金不足则交易整体失败并记录。固定价格 food=2、wood=3。
- plan <id> move <farm|forest|market|home>：耗费一次动作移动。
- unplan <id>：撤销次日安排。
- advance [1..30]：推进，返回每日日志和最终状态。
- log [1..30]：最近若干天的事件；内部保留最后 60 天。
- market：市场库存、价格与有限金库。
- reset CONFIRM：明确确认后清空本小镇进度，不影响其他包。
- help：命令清单。

### 世界规则

三个居民：林（农夫）、乔（伐木工）、温（商人）。每个模拟日固定按 lin、qiao、wen 的顺序执行每人一次动作，然后居民消耗 1 份食物，没有则连续饥饿日 +1；有食物则饥饿清零。每 5 日干旱（农场产量 4→2），每 7 日风暴（木材产量 3→1）；可并发。建住宅消耗 4 木材，每人只能建一次。商人工作从市场金库领取 1 币；交易在居民与市场间移动币、食物、木材，不凭空产生货币。初始总币 76，任何有效动作都应保持总币不变。住处只表示建成，尚无生病、死亡或迁移。

没有手动安排时居民按当前资源和市场用固定启发式决定工作、买卖或建造。顺序、天气和策略完全确定，重复初始状态和命令得到相同演化。该模型不是经济预测；默认政策不是最优策略，可比较不同计划的资源、饥饿率、住房和市场状态。移动是抽象动作，其他劳动或交易自动更新地点，不模拟路径成本。第三方 LLM 可以通过 OS 发命令，并读取 JSON 日志，但软件本身不需要真实 API。

### 持久性、失败与边界

所有状态以一份 JSON 字符串存于 $app.state，一次合法命令最多一次写入。命令语法/数量出错不会写入；经济条件失败计入当日事件，仍消耗当日动作。进程重新创建后读取同一应用状态即可继续。当前只支持一个写入服务实例（跨对话没有 CAS/事务，不应并发启动同包的多个写者）。软件管理器负责启动与根授予。data.json 的 program.content 与 program.py 完全一致；后者仅用于阅读与离线测试。

### 离线测试

从 AVM1 根目录执行：

```powershell
& 'D:\ComputerST\Miniconda\envs\avm\python.exe' -m pytest -q -p no:cacheprovider packages/townsim/test_townsim.py
```

测试覆盖声明式包仓库装载、原生程序节点、用户态根赋予、实际 plm.command 运行、持久状态、坏输入不改状态、有限市场与确定性。无 LLM API。
