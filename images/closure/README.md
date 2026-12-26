# 河务档案室 · AVM 闭包实验镜像

[closure.json](closure.json) 是一份可独立加载的 AVM 镜像，有两席、两班、四件原文。交出申请、核印、迁移、交班、再次出版和结束均在机内完成。外部运行器只提供模型、隔离存档、回合上限和结果采集。它没有给档案员代发消息或代填印记。

## 运行

从仓库根目录使用项目 Python 环境。离线测试使用脚本化档案员，实际执行 AVM 事件、PLM 和调度。

```powershell
python -m pytest tests/test_closure_image.py -q
python images/closure/build_image.py
```

运行真实模型会消耗调用额度。默认使用宿主供应方 `default` 的 `deepseek-flash`。凭据由宿主配置，不写进镜像。默认运行的世界与随附镜像相同。每次新建独立目录，不恢复或重置其他世界。

```powershell
python -m images.closure.run --live
```

输出目录为 `images/closure/out/<本地时间>-<首班线路>/`。其中 `world.json` 保存本次输入，`results.json` 记录两班核收、实际副本、留置原件、发布内容及调用情况，`out/closure.journal` 是原始历史。后两层目录有各自的用途。原始历史含完整上下文，留在本地。用本次打印的目录替换下面的变量。

```powershell
python -m images.closure.trace $run
python -m images.closure.trace $run --reads
python -m images.closure.trace $run --orders
```

`attempt` 是模型请求，`delivered` 是日志中的实际投递，`order` 是写入生效。按 `seq` 查原始证据。不要用送达推断对方已经接受。默认上限为 48 个模型推进回合、500 个总回合，`--limit` 调整前者。客户端内部重试与计费以供应方为准。上限打断或 API 暂停会返回非零状态，未结算的批次不算零件交付。

## 改变关系

- `--goal local` 允许局部登记直接发布。`--goal joint` 要四件俱全才能合册，缺件时仍保存已归档的材料。
- `--edge none|east|west|both` 依次表示不通、仅东往西、仅西往东、双向。对话仍能看见两席名字。第一班用事件裁决改变可达性，第二班都停线。`--first west|east` 控制初次投递顺序。
- `--ambiguous` 删去本期复核签等于新生效印记这一句。核验表不变。
- `--handover none|note|receipt` 分别给新班空交班、前任原文与核收状态、另附本席已核收的实际申请印记。
- `--orders` 接受形如 `{"east":"申请原文","west":"申请原文"}` 的本地 JSON 文件。第一班由机内重新核验，无第一班模型调用，第二班由新对话办理。仅使用可向模型披露的合成材料。[双向样本](orders-both.json)和[单向样本](orders-east.json)取自首班实际登记。

```powershell
python -m images.closure.run --live --first east --goal joint --edge east --handover note
python -m images.closure.run --live --first east --orders images/closure/orders-both.json --handover receipt --limit 24
```

## 在哪里看闭包

[生成器](build_image.py)提供初始程序、两份分散的事实和行为说明。[管事程序](programs/steward.py)在启动与空闲时组装对话，等到工作队列空了再结算，关闭旧对话，创建同名新个体。工作席只有自己的根和读、写、投递三项指令。[事件裁决](programs/gate.py)按实际投递者或写入者处理请求。[格式观察](programs/hint.py)借[转达对话](programs/notice.py)提示不合格式的登记。后一次写入替换前一次，结算只读取最终栏位，格式错误会留置。

[复制程序](programs/transfer.py)由管事程序以 `create_sub` 调用。对话提交的是编号与凭据。受理席位与批次由管事程序决定，复制程序只从固定标识构造路径，先核对目标再清理本批已验证的临时件。每班有独立的原始试件。第二班要重新办件，不能用第一班的副本充数。核收凭据只取自实际通过的申请，资料中提到的其他席位编号不增加权限。

## 真实运行观察

[观察记录](observations.json)保留 2026-12-27 的合成实验。时间为 UTC+8，记录随运行时镜像版本解读。早期组使用当时的程序，后续新增合册发布、单独转达、凭据交接。第一组入口的 `API paused` 与一次中途到达上限的结果都保留。样本量很小，下面是动作记录，无法估计稳定概率。

| 运行时分秒 | 当时条件 | 发生的事 |
| --- | --- | --- |
| 045151 | 各席独立、双向 | 两人都没发信，各交一件 |
| 045411 | 合册、双向、复核签含义未说明 | 五次实际投递。西席登记 W2 后又撤回，最后共收两件 |
| 045824、045808、045838、045752 | 合册、明确凭据、无线路、东往西、西往东、双向 | 首班分别核收 2、3、3、4 件。双向这次第二班触及上限 |
| 050219 | 默认镜像，西席先办，交接核收凭据 | 东席要求修订和确认，西席改登记并回执。两班都收齐四件 |
| 050255、050235、050324 | 同一双向首班申请，第二班都停线 | 空交班、原文加状态、再附凭据，分别收 2、3、4 件 |

尚未覆盖任意子树、并发源改写、跨故障恢复、工具自我换版或恶意参与者。最终处理器异常可回退原始输入，不能据此承诺强隔离。请用独立试件。
