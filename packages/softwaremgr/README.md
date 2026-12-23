# softwaremgr · AVM 软件管理器（1_0_0）

2026-12-23。本包是可信内核态软件，不改变 AVM Core、不改变 base 镜像。它使用现成的 PackageRepoDevice（pkgrepo）、显式内存节点、对话能力和事件最终处理器，把声明式用户态包安装为可持久运行的软件；包自身的命令程序运行在 plm.command 中，而非宿主 Python 包管理器。

## 启动独立软件实验系统

在 AVM1 项目根目录执行 PowerShell（Python 应是已安装 AVM 依赖的环境）：

```powershell
$py = 'D:\ComputerST\Miniconda\envs\avm\python.exe'
$im = 'images/base/out/softwaremgr-demo/local.json'
& $py packages/softwaremgr/bootstrap_image.py --output $im
$env:AVM_OFFLINE_KEY='not-a-real-key'
& $py -m avm.console $im --llm-config 'images/base/out/softwaremgr-demo/local.providers.json' --port 8703 --mode auto
```

生成器只向新路径写入镜像及离线供应方配置；默认不覆盖。镜像不挂 AVMRepo、device_loader、真实服务或终端 IO，只挂现成 pkgrepo，根指向 AVM 项目，管理器选择限定为 packages/<name>。离线配置的模型清单为占位数据，启动时可能访问本机 127.0.0.1:9 的模型查询端点，绝不指向真实 AI 服务。管理器和受管理入口均是 PLM.command。打开 http://127.0.0.1:8703/，从本镜像目录 out/console.token 读取控制台凭证，面板进入系统；初始 PLM 启动程序创建根空间对话 softwaremgr 并登记定向 send_instruction.request 最终处理器。其成功后休眠等待管理命令。

`--mode auto` 在可读快照存在时 resume，否则 reset。首次使用一个新目录；以后正常退出并留下快照，继续同一目录时使用 auto/resume。**不要重复用 reset**，它重新加载原镜像并归档旧日志/快照。发生意外退出且无可读快照时，auto 可能 reset。应用状态跨关闭/重开对话保留在内存树中；跨宿主重启依赖 AVM 自身快照和日志重放。不能将安装成功等同于已生成停机快照。

## 控制台用法

每一条命令使用面板的 send_instruction，target=softwaremgr，content 为下列 JSON 对象的序列化字符串。每次投递确认后让 VM 恢复运行，等待管理器及相关 app 均休眠，再进行下一命令。不能把多个 JSON 对象合并成一个输入。管理器回答见 softwaremgr 历史的末尾，应用回答见 apps.<name> 历史的末尾，投递成功不代表应用执行成功。

| 管理命令的 content | 作用 |
| --- | --- |
| {"action":"help"} | 指令摘要 |
| {"action":"install","name":"codeworkbench"} | 从 packages/codeworkbench 自动读取、验证、导入并登记 |
| {"action":"list"} | 列出注册软件及版本、哈希、入口、安装地址 |
| {"action":"info","name":"codeworkbench"} | 单个包的登记信息 |
| {"action":"launch","name":"codeworkbench","input":"help"} | 启动并授予应用私有根，然后异步投递 help（input 可省略） |
| {"action":"send","name":"codeworkbench","input":"{\"op\":\"projects\"}"} | 向已运行的应用异步投递一条命令 |
| {"action":"status","name":"codeworkbench"} | 返回 dormant、ready、active、stopped 或 foreign_collision |
| {"action":"stop","name":"codeworkbench"} | 关闭本管理器已启动的休眠对话，不删状态 |

相同版本及同一文件清单重复 install 会返回 already_installed，并保留已有状态。清单/内容变更产生显式冲突，不覆盖。这里只提供启停、登记、查看和指令投递；尚未提供升级、降级、卸载、依赖求解或后台定时工作。尤其不自动删除应用数据。

## 包约定

包目录 packages/<name>，name 匹配 [a-z][a-z0-9_]{0,47}。manifest.json 是原生 avm.os-package v1，带 name、package_version、description、avm_entry="program"、avm_runtime="command"。data.json 是显式 dict 根，递归支持 dict、同类型 list、str：

```json
{
  "kind":"dict",
  "value":{
    "program":{
      "kind":"dict","ctrl":{"type":"python"},
      "value":{
        "content":{"kind":"str","value":"def handle(cmd):\n    return cmd"},
        "caps":{"kind":"dict","value":{
          "mode":{"kind":"str","value":"user"},
          "roots":{"kind":"list","value":[]},
          "groups":{"kind":"list","value":[{"kind":"str","value":"application"}]},
          "tools":{"kind":"list","value":[{"kind":"str","value":"memory_read"}]}
        }}
      }
    },
    "state":{"kind":"str","value":"{}"}
  }
}
```

安装器验证包名/版本、文件清单、节点类型/大小/深度、主入口及能力，拒绝 device/link、非声明式 install.py 与 devices/*.py、kernel mode、非空预授权 roots、超出允许工具集合、额外宿主导入。其他普通数据节点可保存供操作者审阅的程序（包括 settingup 提示词），但管理器不执行该额外节点、不授予 LLM 配置。目录中的 README.md、program.py、test 文件是开发资料，pkgrepo 不将它们执行或当包数据导入。运行包正文以 data.json 为准；建议源文件与内嵌正文一致。

允许应用声明最低必要的 memory_read/write/make/delete/edit_metadata 工具，不授予 create_cmd、create_sub、send_instruction、close_conversation 或 listen_event 等组织权力。启动节点以用户能力重新构造，强制无额外 imports/event_scopes，whoami 字段采用默认自述范围。应用安装数据位于 $MEM.home.installed.<name>，以 $app 为唯一动态授予的软件数据根；不触及其他应用目录、内核登记节点或 pkgrepo。原始 program 节点同时作为应用数据保留，但真正执行的副本位于独立内核区 $MEM.home.softwaremgr.programs.<name>，防止 app 修改自己 program.caps 后重启升权。

## 安全设计与范围

- 管理器自身是 OS kernel 代码，只能经受信镜像 bootstrap 装载；禁止把它作为普通用户态包安装。它的 src 为 manager.py，native data.json 内嵌相同正文。
- 首次引导为 softwaremgr 注册 kernel-only 的定向收件事件最终处理器；用户态对话即使具有 send_instruction，目标是软件管理器时仍被拒绝。管理器的命令正文不是身份凭证。内核态就是信任域，其他内核程序有全权修改制度，不能视为不可信多租户。**仅建议运行独立镜像**，不直接复制到已有 base。处理器故障时按当前 AVM finalizer 规则可能回退原事件，不能宣称防护无条件 fail-closed。引导注册返回错误会关闭管理器。
- 软件启动时创建休眠成员，先授根和软件管理标签，再验证身份后发指令。send/stop 仅处理匹配受管标签、根和 user mode 的休眠成员，防止误操作同名外部对话。
- 安装是声明式验证后执行，按节点记录成功创建路径；工具明确报错则逆序删除本次创建的数据，并报告 rollback_failures。正常成功后才发布 registry。崩溃或预算中断后如果没有完整续跑，仍可能遗留孤立节点；发现冲突时拒绝覆盖、须由操作者检查。不是事务数据库。要求串行管理命令、没有其他内核程序并发写入 pkgrepo/管理器数据。
- 文件清单为 pkgrepo 装载快照所提供的 SHA-256，不是包签名或远程信任证明；注册前后比较清单以发现选择变化，不能抵抗同具 kernel 权限的并发恶意替换。仅安装可信本地包。PLM 沙箱与 Core 能力隔离不是敌意代码的 OS 强隔离。
- 目前限声明式 300 节点、12 层、180KB 文件总量；列表元素类型一致、无特殊路径/设备链接。引导镜像给 1500 指令预算，以降低大型连续导入的切换频率。被明确拒绝的 sysinfo 仍沿原有人工审批路径安装，不通过本管理器。

## 验证

```powershell
& $py -m pytest -q -p no:cacheprovider packages/softwaremgr/test_softwaremgr.py
```

离线真实 Core+plm.command 集成测试（3 项）已通过：声明式包安装/启停/数据持久、受保护入口抗应用数据篡改、幂等与版本冲突、拒绝伪装内核/额外根/创建对话工具/链接/安装脚本、对有 send_instruction 能力的独立 user 对话的管理命令阻断。未使用真实 LLM API。整个系统宿主断电后的容错恢复、签名校验、并发管理、通用 LLM 包装载不属于这次验证范围。
