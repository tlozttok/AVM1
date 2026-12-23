# StoryRoom 1_0_0

一个 AVM 用户态角色扮演状态机。控制台发送一条命令，程序按当前世界状态给出结果并休眠，状态跨轮同时留在内存。核心不依赖 AI API，也不访问真实系统。

- 场景、角色设定、私有已知事实、移动与共享事实。角色视角不返回其他角色的私有知识、隐藏动作条件或不可见历史。
- 动作必须满足角色、地点、已知事实和布尔状态约束；状态只在成功命令后整体写回一次。普通对话记录为发言，不会变成世界事实。
- packet 生成角色扮演上下文，可以交给其他 LLM 扮演角色；LLM 提出的动作/话语经本程序执行才成为状态变化。它不是已自动连接真实 LLM 的主持人。
- 支持自定义 JSON 世界；状态最多保留最近 80 条记录、最多 16 房间、12 角色、40 事实、60 动作。角色扮演视角是游戏机制，不能当作真实安全隔离；操作员可以选择不同角色，应用根仍含完整世界。建议单运行实例。

## 安装/运行

manifest.json 与 data.json 是 AVM 原生软件包，管理器将其安装到 $MEM.home.installed.storyroom，动态授权 $app 根，启动 program，运行时 plm.command。只需 memory_read 和 memory_write，无设备、无外部安装脚本、无 API。

发送 help 查命令；look 查看旅客视角。默认世界《静默星港》已在 turn=0：

1. {"op":"look","actor":"traveler"}
2. {"op":"act","actor":"traveler","action":"inspect_console","expected_turn":0}
3. {"op":"act","actor":"traveler","action":"verify_safe","expected_turn":1}
4. {"op":"act","actor":"traveler","action":"restore_air","expected_turn":2}
5. {"op":"packet","actor":"ship_ai"}  查看舰载系统自己能知道的内容和可用动作。
6. {"op":"tell","actor":"ship_ai","to":"traveler","fact":"last_dock","expected_turn":3}
7. {"op":"act","actor":"ship_ai","action":"release","expected_turn":4}
8. {"op":"act","actor":"ship_ai","action":"navigate","expected_turn":5}
9. {"op":"history","actor":"companion"}  同伴只能查看其当时在场或参与的事件，不会追溯取得舰桥私密对话。

可在任意回合发送 {"op":"say","actor":"traveler","to":"ship_ai","text":"请告诉我下一目的地"}，这是一段仅对说话者与收听者可见的发言，不会凭空使系统知道未知地点。tell 只能共享自己已知的世界事实。expected_turn 可选，但建议使用以避免重复执行旧指令。

## 自定义故事

{"op":"new","confirm":true} 明确重新开始默认故事。若带 world 对象则用新故事替换目前单存档。world 结构参见 data.json 的 template 字段（JSON 字符串），顶层：
- title、default_actor、rooms（id->描述）、facts（id->事实文本）、flags（id->布尔值）。
- actors: id->{name,role,room,knows:[事实id]}。
- actions: id->{actor,room,label,summary,need_flags?,need_facts?,set_flags?,learn?:{角色id:[事实id]},move?:{角色id:房间id}}。
- 标识使用小写英文字母、数字或下划线。只在条件满足时显示可执行动作。
- 拒绝无效 JSON、未知标识和动作、过大的场景、重复和越权事实。失败不增加回合或写入状态；保留世界状态，直到明确 new。
- 不提供随机模拟、真实身份鉴权、多存档或者自动调度 NPC；可以通过其它 AVM 对话或人工根据 packet 扮演角色。

program.py 是 data.json 中 program.content 的源码。仅修改包内源文件，重新生成 data.json 的 content 后再安装。测试脚本使用本机 AVM Core、原生 pkgrepo、用户态能力及 PLM.command 的实际工具调用与调度，不调用真实 AI API。

## 接入 AVM 的 LLM 角色对话（手工协调）

包内 role_template.txt（也作为 data.json 的 role_template 字符串节点）可直接复制为新 AVM settingup 对话的 system content。为该角色对话设置 user mode、空根和空工具集；操作者调用本软件的 packet（指定角色），只把返回的 JSON 交给该 AI，而非让 AI 获得整个 $app。将 AI 输出的单条 act/say/tell JSON 作为下一条命令送给 StoryRoom，然后再提取新的 packet 交给 AI。这样可组合多个各自不持有世界根的角色对话，交替控制同一个确定性状态机。此模板不自动创建或调用真实 API；不能把任意模型输出当作已执行动作。支持 expected_turn 防止旧包竞争后重复推进；真正的身份 ACL、长期消息自动路由与多角色并发调度留给上层 AVM 软件。
