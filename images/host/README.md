# AVM 宿主访问镜像

本镜像从[母板](../base/README.md)生成。启动后，两个用户态时钟对话持续互投，每次往返约 250 毫秒加执行与调度开销。面板的暂停按钮在下一个安全点接管执行权，继续按钮让出执行权。关机程序先关闭两个时钟对话，再按母板的规则等待其他对话收尾。日志、内存和快照保存在本目录的 `out/`，与母板分开。

## 启动与配置

从仓库根目录运行。控制台沿用母板的依赖和面板构建步骤。无需配置宿主服务就能使用两个时钟。

```powershell
python scripts/run_console.py images/host/host.json
```

**从旧版升级时**，默认启动会恢复旧快照里的模型目录和 `plm.command` 参数，时钟仍按旧速度运行。若要从新镜像重新开始，先正常关闭旧实例，再运行 `python scripts/run_console.py images/host/host.json --mode reset`。这会归档旧日志和快照并新建运行状态，旧对话和内存不会带入新状态。需要接续旧现场时保留原启动方式。

若要读取宿主信息，先按[服务端说明](../../host_info_service/README.md)准备并启动回环服务。宿主另行准备私有的客户端 JSON 文件，例如 `$HOME/.avm-host-info/client.json`。文件使用 UTF-8，仅允许宿主运行账户读取，放在 AVM 可读目录之外。以下路径和令牌均需替换。

```json
{
  "image": "D:/ComputerST/Code/Project/AVM1/images/host/host.json",
  "devices": {
    "devices.host": {
      "port": 8743,
      "ca_file": "C:/Users/Example/.avm-host-info/cert.pem",
      "token": "<服务端单独授予此客户端的令牌>",
      "allow": ["system.info.v1", "process.count.v1"]
    }
  }
}
```

用 `(Resolve-Path images/host/host.json).Path` 核对镜像路径。以专用进程环境指定配置文件的绝对路径，然后启动。

```powershell
$env:AVM_HOST_INFO_CONFIG = Join-Path $HOME '.avm-host-info/client.json'
python scripts/run_console.py images/host/host.json
```

客户端每次采样重新读配置。镜像标识按装载目录和镜像名加 `.json` 匹配，挂载键精确匹配 `devices.host`。路径用于区分运行环境，无法鉴别同一路径下被替换的代码，宿主仍须信任所装载的镜像和设备。服务证书应覆盖 IP 地址 `127.0.0.1`。仅填客户端自己的令牌和用于验证服务的公共证书，私钥和整个策略文件留在服务端。实际采集范围取设备构造参数 `allow`、客户端配置与服务策略的交集。

## 通过 memory_read 使用

| 引用 | 含义 |
| --- | --- |
| `$MEM.devices.clock.utc` | 同步取得宿主 UTC 时间，精确到毫秒 |
| `$MEM.devices.host` | 离线说明 |
| `$MEM.devices.host.describe` | 请求可用目录，返回相对句柄 |
| `$MEM.devices.host.read.system.info.v1` | 请求系统类别 |
| `$MEM.devices.host.read.process.count.v1` | 请求服务账户可见的进程数，需要服务安装 psutil 并授权 |

后三条各自提交一次异步请求。假设返回 `result.abc`，下一次读 `$MEM.devices.host.result.abc.status`。状态为 `pending` 可稍后再查，`ready` 时读同级 `data`，`failed` 时读同级 `error`。目录里的 `command` 同样相对于设备挂载点。未配置或镜像不匹配返回 `unconfigured`，证书验证失败返回 `identity_failed`，服务拒绝令牌返回 `auth_failed`。

设备最多同时执行两次请求，另可排队八次。五秒总期限含排队。每个实例保留 32 个槽，优先淘汰最早完成的结果。实例重建后旧句柄返回 `unknown_result`。同一设备的读者可以读取已知结果句柄，已读文本可能进入模型输入、日志及快照。按需将整台设备单独授予对话，不要把整个目录授出。

## 用时钟等待结果

`clock_a` 给 `clock_b` 投递 `out`，后者成功向前者投递 `back` 算一拍。两个对话都只有 `send_instruction` 权限。两个时钟对话使用镜像声明的 [plm.clock_paced](clock_plm.py)，它继承自 `CommandPLM`。其他程序的执行器保持原样。时钟程序产生 `send_instruction` 时，PLM 在交回 Core 前同步等待 125 毫秒，因此一拍约 250 毫秒加执行开销。工具回执收尾和没有投递的输入不等待。等待发生在单次推理期间，面板暂停在下一安全点生效。推理阻塞、调度延迟和面板接管都会拉长间隔，继续时不会补拍。后台请求仍可能完成或超时。循环持续消耗计算并增加历史和日志，空闲时可手动暂停。

根空间中的内核态程序可以为单次读取创建一个检查对话并登记同名观察分支。以下片段用于 `plm.python` 的生成器函数内。`wait_1` 是独立的成员名，同时用作分支名。并行请求各用一个未占用的名字。接收者应能处理 JSON 消息，例如一个等待结果的 LLM 对话或 `plm.command` 对话。示例中的 `receiver` 需替换为已有接收者路径。

```python
handle = yield from memory_read("$MEM.devices.host.read.system.info.v1")
if not handle.startswith("result."):
    return handle
created = yield from create_cmd(
    system_ref="$MEM.sys.programs.host_wait", para_ref="$MEM.sys.para.host_wait",
    space_path="", member_name="wait_1",
)
if created != "Success created: wait_1":
    return created
receipt = yield from listen_event(action="apply", changes=[{
    "op": "add", "parent": "send_instruction.result", "name": "wait_1",
    "role": "observe", "handler_ref": "$MEM.sys.handlers.on_tick",
    "notify_to": "wait_1",
    "params": {"id": "job1", "handle": handle, "target": "receiver"},
}])
if receipt != "事件树已更新":
    yield from close_conversation("wait_1")
    return receipt
```

观察分支在回程交付时提交通知候选。检查程序每次得到 `check` 后读状态，待定时休眠。终态时先移除观察分支，再投递例如 `{"id":"job1","handle":"result.abc","status":"ready"}`。成功后检查对话自行关闭，失败则保留未送达记录，可查 `$MEM.conversations.wait_1.messages`。接收方仍需自己取数据。若修改了回程的结果最终处理器，须允许观察通知通过。手工取消等待时先移除分支，再关闭检查对话。

## 重建与验证

```powershell
python images/host/build_image.py
python -m pytest tests/test_host_image.py tests/test_host_info_device.py -q
```

重建只更新种子镜像（包括 `plms` 声明和时钟参数对它的引用），不会删除 `out/` 中的旧存档。已有快照保存其程序、参数和设备来源，恢复时校验设备哈希。新快照沿用限速配置，旧快照保留其原有程序和参数。测试使用临时目录和受控样本，回环测试需要服务端的 h11 依赖和 OpenSSL。
