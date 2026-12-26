# 宿主信息服务的启动、授权与只读 RPC

在仓库根目录单独启动。服务仅监听 `127.0.0.1`，每条 TLS 连接处理一次 HTTP/1.1 `POST /rpc`。启动服务不会给 AVM 镜像挂载设备。

## 宿主准备

使用 Python 3.12 或 3.13。以下示例用 PowerShell。服务依赖单独安装，AVM 运行时无需导入本包。

```powershell
python -m pip install -r host_info_service/requirements.txt
```

在仓库和 AVM 可读文件根之外选一个私有目录。下例以 `$HOME/.avm-host-info` 为例。限制策略文件和私钥的读取权限，避免把它们放进镜像、设备参数或日志。准备含 IP 地址 `127.0.0.1` 的 PEM 服务证书及对应的无口令 PEM 私钥。已有证书可跳过生成步骤。以下命令供首次本机试用，在新目录中生成自签证书和一份仅允许读取系统类别的策略。已有目录请勿覆盖。

```powershell
$dir = Join-Path $HOME '.avm-host-info'
New-Item -ItemType Directory -Path $dir -ErrorAction Stop
Set-Content -Encoding ascii -Path "$dir/openssl.cnf" -Value @('[req]', 'distinguished_name=dn', '[dn]')
openssl req -config "$dir/openssl.cnf" -x509 -newkey rsa:2048 -nodes -days 30 -subj /CN=localhost -addext subjectAltName=IP:127.0.0.1 -out "$dir/cert.pem" -keyout "$dir/key.pem"
python -c "import json,secrets,sys; json.dump({secrets.token_urlsafe(32): ['system.info.v1']}, open(sys.argv[1], 'x', encoding='utf-8'))" "$dir/policy.json"
python -m host_info_service --port 8743 --cert "$dir/cert.pem" --key "$dir/key.pem" --policy "$dir/policy.json"
```

用 Ctrl+C 停止。证书或私钥轮换后重启。客户端应先用受信任的证书验证服务身份，禁用代理、重定向和明文回退。仅将该客户端自己的令牌交给它，避免分发整份授权文件或私钥。

## 授权与撤销

`policy.json` 为 UTF-8 JSON 对象。每个键为独立的 Bearer 令牌，取 32 到 128 个字母、数字、下划线或短横线。值为精确到版本的授权数组。下列占位符需换成各自随机生成的令牌。

```json
{
  "<令牌甲>": ["system.info.v1"],
  "<令牌乙>": ["system.info.v1", "process.count.v1"]
}
```

服务在每次处理请求时重读文件。建议用完整的新文件原子替换原路径。清空数组会保留身份并禁止所有采样，删除键会撤销身份。撤权影响后续校验，已经开始的采样不会中止。重复键、未知版本、错误格式或缺少策略会阻止启动，运行时遇到无效策略会拒绝请求，不复用旧授权。

## 消息与限制

请求头使用 `Content-Type: application/json` 和 `Authorization: Bearer <令牌>`。请求体为单个 UTF-8 JSON 对象，`id` 为客户端生成的字符串。下列各行独立发送。

```jsonl
{"jsonrpc":"2.0","id":"q1","method":"service.describe","params":{"protocol":1}}
{"jsonrpc":"2.0","id":"q2","method":"collector.read","params":{"protocol":1,"collector":"system.info","version":1,"args":{}}}
{"jsonrpc":"2.0","id":"q3","method":"collector.read","params":{"protocol":1,"collector":"process.count","version":1,"args":{}}}
```

目录返回已授权条目的说明及输入输出约定。读取时再次检查权限。成功结果包含协议、采集器、版本、UTC 起止时间和 `value`。系统类别仅为 `windows`、`linux` 或 `macos`。进程计数取服务账户本次枚举可见的不同 PID 数，枚举失败不会返回零或部分计数。缺少 psutil 时读取进程数会得到 `unavailable_collector`。

请求体上限 4 KiB，应答体上限 16 KiB。3 秒预算从处理连接开始，包含 TLS 握手和收取请求。最多同时处理 32 条连接、执行 4 次采集。采集超时后，后台调用在实际退出前继续占用名额。目录读取不占采集名额。

认证失败返回 HTTP 401，过大的请求体返回 413，策略无法读取或解析返回 503。RPC 错误使用 HTTP 200，检查 `error.data.code` 区分 `policy_denied`、`permission_denied`、`busy`、`timeout`、`collection_failed` 等。每次重发都会重新取样。

## 离线验证

```powershell
python -m pytest tests/test_host_info_rpc.py tests/test_host_info_server.py -q
```

测试用临时证书验证回环 HTTPS，用模拟枚举验证进程统计。没有 OpenSSL 命令行工具时，涉及临时证书的测试会跳过。
