# discussionboard：能整理，也能复查的讨论板

此包来自 AVM 讨论社区构想：把问题、方案、思考和双人对话留成可引用的帖子，不用赞踩，也不把讨论堆成无限嵌套的回复树。PLM 负责记账和统计；是否无意义、是否值得合并，由主持人判断。

**运行条件**：原生 avm.os-package v1，管理器加载 packages/discussionboard，创建 program（plm.command，user 模式）并授予安装目录的 $app 根。命令是发给这一个软件对话的 JSON 字符串。状态保存在 $app.state。无 LLM、网络或宿主设备依赖。源码 program.py 与实际加载的 data.json 中的程序正文一致，测试会核对。

入口也接受纯文本 help（等价于 {"action":"help"}）。

## 五分钟试用
依次投递以下命令。响应的 ok 表示操作是否提交；rev 是已提交的修改序号。
```jsonl
{"action":"post","kind":"question","author":"林","title":"日志保存多久？","body":"试验需要追溯两周。"}
{"action":"reply","post":"P1","author":"莫","body":"建议保留十四天，按日归档。"}
{"action":"post","kind":"solution","author":"林","title":"归档方案","body":"每天生成摘要。","ref":"P1"}
{"action":"show","id":"P1"}
{"action":"status","id":"P1","value":"resolved","reason":"方案在 P2","author":"主持"}
{"action":"browse","status":"resolved","query":"日志"}
```

- **发帖**：kind 可为 question、solution、thought、dialogue；默认 question。ref 引用已有帖子。双人对谈用 members 指定两个署名；作者及该帖平级回复必须是其中一人。其他帖子不限制署名。普通回复只认 post，不接受 parent/reply_to；要就某段再讨论时开一个引用原帖的新帖。
- **浏览**：browse 可选 query（标题/正文子串）、kind、status；show 展示正文及平级回复。列表均可用 offset（从 0）/limit（1–30）。浏览的 comments 为当前可见回复数；审核隐藏后会减少。查看合并前 ID 自动显示主帖及所有合并来源正文、可见回复。
- **整理**：merge 用 source、target、reason、author，保留原帖和回复来源，双人对谈不参与合并。hide / restore 用 id（P 或 R）、reason、author；隐藏并不删除。status 在 open / resolved 间切换。audit 返回倒序变更记录。所有写命令可携 if_rev，拒绝基于过期版本的修改。错误不提交本次变更。
- **边界**：单个串行服务会话；这是受信任参与者的记账工具，不校验真正身份、主持权限或语义相似性。署名不是认证，软隐藏不是保密。复合审批或多租户部署需外层路由控制。本版最多 100 帖、300 回复、800 次修改、总状态 36 万字符；限额时明确拒绝，不截断。没有自动拆帖、自动合并、热度排序或自动评审。
- **验证**：从 AVM1 仓库根执行 `python -m pytest -q -p no:cacheprovider packages/discussionboard/test_board.py`。实际包仓库读取 / 真正 AVM 用户态 CommandPLM 对话 / 跨回合状态 / 非法输入 / 合并与双人对谈均覆盖，无外部 API。
