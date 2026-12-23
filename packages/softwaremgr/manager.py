# AVM guest software manager. Runs inside plm.command; no host imports.
REG = "$MEM.home.softwaremgr.registry"
PROGRAMS = "$MEM.home.softwaremgr.programs"
INSTALLED = "$MEM.home.installed"
PARA = "$MEM.home.softwaremgr.para"
ALLOWED_TOOLS = {"memory_read", "memory_write", "memory_make", "memory_delete", "edit_metadata"}

def _json(obj):
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)

def _error(text):
    return isinstance(text, str) and text.startswith(("Error:", "Illegal:", "错误:"))

def _check(text, what):
    if _error(text):
        raise ValueError(what + ": " + str(text))
    return text

def _name(value):
    if not isinstance(value, str) or not re.fullmatch("[a-z][a-z0-9_]{0,47}", value):
        raise ValueError("name must match [a-z][a-z0-9_]{0,47}")
    if value == "softwaremgr":
        raise ValueError("softwaremgr requires trusted bootstrap, not guest install")
    return value

def _read_json(ref):
    text = yield from memory_read(ref)
    return json.loads(_check(text, "read " + ref))

def _registry():
    reg = yield from _read_json(REG)
    if not isinstance(reg, dict):
        raise ValueError("invalid software registry")
    return reg

def _node(kind, value, ctrl=None):
    out = {"kind": kind, "value": value}
    if ctrl is not None:
        out["ctrl"] = ctrl
    return out

def _str(value):
    return _node("str", value)

def _strings(values):
    return _node("list", [_str(x) for x in values])

def _plain(node, kind, label):
    if not isinstance(node, dict) or node.get("kind") != kind or "value" not in node:
        raise ValueError(label + ": expected explicit " + kind + " node")
    return node["value"]

def _validate(node, depth=0):
    # Reject unsafe types/aliases before any mutation; validate bounded homogeneous lists.
    if depth > 12 or not isinstance(node, dict):
        raise ValueError("invalid node or maximum tree depth exceeded")
    if set(node) - {"kind", "value", "meta", "ctrl"}:
        raise ValueError("unsupported node fields")
    kind = node.get("kind")
    if kind not in {"dict", "list", "str"} or "value" not in node:
        raise ValueError("only explicit dict/list/str nodes; device/link forbidden")
    val = node["value"]
    ctrl = node.get("ctrl", {})
    if not isinstance(ctrl, dict) or not all(isinstance(k, str) and isinstance(v, str) and k for k, v in ctrl.items()):
        raise ValueError("ctrl must be string map")
    if len(ctrl) > 16 or any(len(k) > 80 or len(v) > 4096 for k, v in ctrl.items()):
        raise ValueError("ctrl too large")
    if "meta" in node and (kind == "str" or not isinstance(node["meta"], str) or len(node["meta"]) > 4096):
        raise ValueError("meta must be a bounded string on containers")
    count = 1
    if kind == "str":
        if not isinstance(val, str) or len(val) > 120000:
            raise ValueError("invalid or oversized string")
    elif kind == "dict":
        if not isinstance(val, dict):
            raise ValueError("dict node value must be object")
        for k, v in val.items():
            if not isinstance(k, str) or not re.fullmatch("[A-Za-z0-9_-]{1,64}", k) or k == "-1":
                raise ValueError("unsafe dict key: " + str(k))
            count += _validate(v, depth+1)
    else:
        if not isinstance(val, list):
            raise ValueError("list node value must be array")
        kinds = set()
        for v in val:
            count += _validate(v, depth+1)
            kinds.add(v["kind"])
        if len(kinds) > 1:
            raise ValueError("AVM lists require homogeneous node types")
    if count > 300:
        raise ValueError("package exceeds 300 nodes")
    return count

def _entry(manifest, data):
    entry = manifest.get("avm_entry")
    if entry != "program" or manifest.get("avm_runtime") != "command":
        raise ValueError("only avm_entry=program and avm_runtime=command supported")
    prog = data.get("value", {}).get(entry)
    value = _plain(prog, "dict", "program")
    if prog.get("ctrl", {}).get("type") != "python":
        raise ValueError("command entry must be a python program node")
    content = _plain(value.get("content"), "str", "program.content")
    if not content or len(content) > 120000:
        raise ValueError("program source empty/oversized")
    caps = _plain(value.get("caps"), "dict", "program.caps")
    if _plain(caps.get("mode"), "str", "caps.mode") != "user":
        raise ValueError("kernel apps forbidden")
    if _plain(caps.get("roots"), "list", "caps.roots"):
        raise ValueError("predeclared external roots forbidden")
    groups = [_plain(x, "str", "groups item") for x in _plain(caps.get("groups"), "list", "caps.groups")]
    if groups != ["application"]:
        raise ValueError("caps.groups must be ['application']")
    tools = [_plain(x, "str", "tools item") for x in _plain(caps.get("tools"), "list", "caps.tools")]
    if not tools or len(set(tools)) != len(tools) or set(tools) - ALLOWED_TOOLS:
        raise ValueError("unsafe app tools")
    if "imports" in caps and _plain(caps["imports"], "list", "caps.imports"):
        raise ValueError("extra imports forbidden")
    if set(caps) - {"mode", "groups", "roots", "tools", "imports", "whoami_fields", "event_scopes"}:
        raise ValueError("unknown caps fields")
    # Copy only explicitly allowed values to kernel-protected execution node.
    # App may edit its own $app.program but never this trusted copy.
    return _node("dict", {
        "content": _str(content),
        "caps": _node("dict", {
            "mode": _str("user"), "roots": _strings([]),
            "groups": _strings(["application"]), "tools": _strings(tools),
            "imports": _strings([]), "event_scopes": _strings([]),
        }),
    }, {"type":"python"})

def _make(parent, key, node, made, index=None):
    kind = node["kind"]
    response = yield from memory_make(parent, key, kind)
    _check(response, "make " + parent + "." + key)
    ref = parent + "." + (str(index) if key == "-1" else key)
    made.append(ref)
    if kind == "str":
        _check((yield from memory_write(ref, node["value"])), "write " + ref)
    else:
        if "meta" in node:
            _check((yield from memory_write(ref, node["meta"])), "meta " + ref)
        if kind == "dict":
            for child_key, child in node["value"].items():
                yield from _make(ref, child_key, child, made)
        else:
            for i, child in enumerate(node["value"]):
                yield from _make(ref, "-1", child, made, i)
    for k, v in node.get("ctrl", {}).items():
        _check((yield from edit_metadata(ref=ref, type="set", key=k, value=v)), "ctrl " + ref)

def _rollback(made):
    failed = []
    for ref in reversed(made):
        result = yield from memory_delete(ref)
        if _error(result):
            failed.append({"ref":ref, "error":result})
    return failed

def _absent(ref):
    raw = yield from memory_read(ref)
    # A non-Error read means occupied. Refusal (not missing) also means conflict.
    return isinstance(raw, str) and raw.startswith("Error:") and ("不存在" in raw or "未找到" in raw)

def _parse_files(text):
    files = {}
    for line in text.strip().splitlines():
        parts = line.split()
        if len(parts) != 3 or not parts[1].isdigit() or not re.fullmatch("[0-9a-f]{64}", parts[2]):
            raise ValueError("invalid repository file list")
        if parts[0] not in ("manifest.json", "data.json"):
            raise ValueError("guest installer accepts declarative manifest/data only; installer/device refused")
        if parts[0] in files:
            raise ValueError("duplicate file")
        files[parts[0]] = {"bytes":int(parts[1]), "sha256":parts[2]}
    if set(files) != {"manifest.json", "data.json"}:
        raise ValueError("manifest/data required")
    if sum(v["bytes"] for v in files.values()) > 180000:
        raise ValueError("package too large")
    return files

def _install(name):
    reg = yield from _registry()
    _check((yield from memory_write("$MEM.pkgrepo", "packages/" + name)), "select package")
    first = _check((yield from memory_read("$MEM.pkgrepo.files")), "read file list")
    files = _parse_files(first)
    manifest = yield from _read_json("$MEM.pkgrepo.manifest")
    data = yield from _read_json("$MEM.pkgrepo.data")
    last = _check((yield from memory_read("$MEM.pkgrepo.files")), "confirm file list")
    if last != first:
        raise ValueError("repository selection changed")
    if not isinstance(manifest, dict) or manifest.get("format") != "avm.os-package" or manifest.get("version") != 1 or manifest.get("name") != name:
        raise ValueError("manifest name/format/version mismatch")
    if any(k in manifest for k in ("device", "devices", "kernel_bootstrap")):
        raise ValueError("host devices/kernel bootstrap forbidden")
    ver = manifest.get("package_version")
    if not isinstance(ver, str) or not re.fullmatch("[A-Za-z0-9_-]{1,64}", ver):
        raise ValueError("invalid package_version")
    desc = manifest.get("description", "")
    if not isinstance(desc, str) or len(desc) > 4096:
        raise ValueError("invalid description")
    if name in reg:
        old = reg[name]
        if old.get("files") == files and old.get("version") == ver:
            return {"ok":True, "action":"install", "name":name, "status":"already_installed", "version":ver}
        raise ValueError("version/content conflict; no overwrite or upgrade")
    count = _validate(data)
    if data["kind"] != "dict":
        raise ValueError("package root must be a dict")
    launch = _entry(manifest, data)
    dest = INSTALLED + "." + name
    p = PROGRAMS + "." + name
    if not (yield from _absent(dest)) or not (yield from _absent(p)):
        raise ValueError("occupied install path; inspect partial/orphan installation")
    made = []
    try:
        yield from _make(INSTALLED, name, data, made)
        yield from _make(PROGRAMS, name, launch, made)
        # Only publish registry entry after all imports succeed.
        entry = {"version":ver,"description":desc,"files":files,"runtime":"command",
                 "installed_at":dest,"program_ref":p,"path":"apps."+name}
        reg[name] = entry
        _check((yield from memory_write(REG, _json(reg))), "publish registry")
    except Exception as exc:
        reg.pop(name, None)
        failures = yield from _rollback(made)
        return {"ok":False,"action":"install","name":name,"error":str(exc),
                "rollback_failures":failures}
    return {"ok":True,"action":"install","name":name,"status":"installed","version":ver,
            "nodes":count,"installed_at":dest,"path":"apps."+name}

def _summary(path):
    response = yield from memory_read("$MEM.conversations."+path)
    if _error(response):
        if "对话路径不存在" in response:
            return None
        raise ValueError("cannot query conversation: "+response)
    info = json.loads(response)
    if not isinstance(info, dict) or info.get("path") != path:
        raise ValueError("unexpected conversation summary")
    return info

def _owned(name, rec, info):
    if info is None:
        return False
    roots = json.loads(info.get("roots","{}"))
    return (info.get("mode") == "user" and info.get("meta",{}).get("softwaremgr_name") == name
        and info.get("meta",{}).get("softwaremgr_data_sha256") == rec["files"]["data.json"]["sha256"]
        and roots.get("app",{}).get("target") == rec["installed_at"] and not roots.get("app",{}).get("core")
        and set(roots) <= {"app","caps","whoami"})

def _control(data):
    return _check((yield from memory_write("$MEM.control",_json(data))), "control")

def _deliver(path, content):
    if not isinstance(content,str) or not content or len(content) > 20000:
        raise ValueError("input must be nonempty string <= 20000 characters")
    _check((yield from send_instruction(target=path, content=content)), "send")
    return {"ok":True,"action":"send","path":path,"delivery":"submitted; result is asynchronous"}

def _app_action(action, name, rec, spec):
    path = rec["path"]
    info = yield from _summary(path)
    own = _owned(name,rec,info) if info is not None else False
    if action == "status":
        return {"ok":True,"action":action,"name":name,"path":path,
                "state":("stopped" if info is None else info.get("state","unknown") if own else "foreign_collision")}
    if action == "launch":
        if info is not None:
            if not own:
                raise ValueError("conversation name collision")
            if "input" in spec:
                if info.get("state") != "dormant":
                    raise ValueError("application busy; wait until dormant")
                yield from _deliver(path,spec["input"])
            return {"ok":True,"action":action,"name":name,"path":path,"status":"already_running"}
        if "input" in spec and (not isinstance(spec["input"],str) or not spec["input"] or len(spec["input"]) > 20000):
            raise ValueError("input must be nonempty string <= 20000 characters")
        # Create is dormant. Mark and bind before any user instruction.
        result = _check((yield from create_cmd(system_ref=rec["program_ref"],para_ref=PARA,space_path="apps",member_name=name)), "create")
        if result != "Success created: " + path:
            # Do not close arbitrary parseable return path. Operator must inspect.
            raise ValueError("unexpected create path; inspect manually: "+str(result))
        try:
            yield from _control({"action":"set_conversation_roots","path":path,"roots":{"app":rec["installed_at"]}})
            yield from _control({"action":"set_conversation_meta","path":path,"meta":{
                "softwaremgr_name":name,"softwaremgr_data_sha256":rec["files"]["data.json"]["sha256"]}})
            check = yield from _summary(path)
            if not _owned(name,rec,check):
                raise ValueError("capability assignment did not verify")
        except Exception as exc:
            closed = yield from close_conversation(target=path)
            return {"ok":False,"action":action,"error":str(exc),"cleanup":closed}
        if "input" in spec:
            yield from _deliver(path,spec["input"])
        return {"ok":True,"action":action,"name":name,"path":path,"status":"started",
                "delivery":"submitted; result is asynchronous" if "input" in spec else None}
    if info is None:
        if action == "stop":
            return {"ok":True,"action":action,"path":path,"status":"already_stopped"}
        raise ValueError("application not running; launch first")
    if not own:
        raise ValueError("conversation name collision; refusing operation")
    if action == "send":
        if info.get("state") != "dormant":
            raise ValueError("application busy; wait until dormant")
        return (yield from _deliver(path, spec.get("input")))
    if action == "stop":
        if info.get("state") != "dormant":
            raise ValueError("application busy; wait until dormant")
        result = _check((yield from close_conversation(target=path)), "close")
        return {"ok":True,"action":action,"path":path,"status":"stopped","result":result}
    raise ValueError("unknown action")

def handle(cmd):
    try:
        spec = json.loads(cmd)
        if not isinstance(spec, dict):
            raise ValueError("command must be JSON object")
        action = spec.get("action")
        if action == "help":
            return _json({"ok":True,"commands":["install(name)","list","info(name)","launch(name[,input])","send(name,input)","status(name)","stop(name)"],
                          "format":"JSON object; name is local package identifier; input is command string",
                          "policy":"declarative command-mode user packages only; no device/installer/LLM calls; stop preserves state"})
        if action == "install":
            return _json((yield from _install(_name(spec.get("name")))))
        reg = yield from _registry()
        if action == "list":
            return _json({"ok":True,"packages":reg})
        name = _name(spec.get("name"))
        rec = reg.get(name)
        if rec is None:
            raise ValueError("package not installed")
        if action == "info":
            return _json({"ok":True,"name":name,"package":rec})
        if action in ("launch","send","stop","status"):
            return _json((yield from _app_action(action,name,rec,spec)))
        raise ValueError("unknown action")
    except Exception as exc:
        return _json({"ok":False,"error":str(exc)})
