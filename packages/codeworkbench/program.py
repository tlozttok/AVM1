# AVM user-mode command program. No host IO. All durable state is $app.state.
def reply(ok, **fields):
    fields["ok"] = ok
    return json.dumps(fields, ensure_ascii=False, sort_keys=True)

def fail(msg):
    return reply(False, error=msg)

def require(cond, message):
    if not cond:
        raise ValueError(message)

def key(value, label):
    require(isinstance(value, str) and re.fullmatch(r"[a-z][a-z0-9_-]{0,39}", value) is not None, label + " 必须为小写标识符（1-40字符）")
    return value

def text_field(value, label, limit=4000):
    require(isinstance(value, str) and 0 < len(value.strip()) <= limit and len(value) <= limit, label + " 不能为空或超过 " + str(limit) + " 字符")
    return value

def string_list(value, label, limit=20):
    require(isinstance(value, list) and len(value) <= limit, label + " 必须是列表且至多 " + str(limit) + " 项")
    out = [text_field(x, label, 120) for x in value]
    require(len(set(out)) == len(out), label + " 不得重复")
    return out

def must_exist(mapping, k, label):
    require(k in mapping, label + " 不存在: " + k)
    return mapping[k]

def outdated(project, task):
    out = []
    for name, rev in sorted(task["contracts"].items()):
        cur = len(project["contracts"][name])
        if cur != rev:
            out.append({"name": name, "pinned": rev, "current": cur})
    return out

def blockers(project, task):
    out = [d for d in task["depends"] if project["tasks"][d]["status"] != "done" or outdated(project, project["tasks"][d])]
    return {"dependencies": out, "contracts": outdated(project, task)}

def need_ready(project, task):
    b = blockers(project, task)
    require(not b["dependencies"], "依赖未完成或接口已过期: " + ", ".join(b["dependencies"]))
    require(not b["contracts"], "任务接口版本已变化，请 rebase 后再提交")

def latest(task, cmd):
    require(task["status"] == "review", "只有 review 状态可登记证据或复核")
    require(len(task["submissions"]) > 0, "没有提交记录")
    rev = cmd.get("revision")
    require(isinstance(rev, int) and not isinstance(rev, bool) and rev == len(task["submissions"]), "revision 必须等于当前提交版本")
    return task["submissions"][-1]

def status(project):
    rows = []
    for tid, task in sorted(project["tasks"].items()):
        b = blockers(project, task)
        rows.append({"task": tid, "title": task["title"], "owner": task["owner"], "status": task["status"], "ready": task["status"] == "pending" and not b["dependencies"] and not b["contracts"], "blocked": b, "revision": len(task["submissions"])})
    return rows

def help_text():
    return {
        "commands": {
            "new": "project,title",
            "projects": "列举项目",
            "contract": "project,name,actor,spec; 创建/发布下一版接口",
            "task": "project,task,title,owner,acceptance:[检查名],depends:[已存在任务],contracts:[已发布接口名]",
            "start": "project,task,actor (owner)",
            "rebase": "project,task,actor (owner); 以最新接口版本重新开始任务（可重开过期已完成任务），旧提交保留",
            "assign": "project,task,actor (当前 owner),new_owner,note; pending/working 时交接，保留历史",
            "submit": "project,task,actor (owner),artifacts:[{name,text}],note",
            "evidence": "project,task,revision,actor,check,verdict:pass|fail,detail (人工/其他软件报告)",
            "review": "project,task,revision,actor,verdict:accept|changes,note; 复核者不能是提交者",
            "status": "project; 显示任务状态、就绪与阻塞原因",
            "show": "project[,task]; 读取完整项目或任务",
            "handoff": "project,task; 当前任务、接口版本正文、直接依赖最后提交",
        },
        "writes": "可带 if_rev 防止操作基于旧工作台状态；所有身份 actor/owner 都是自报标签，不是身份认证。",
        "state": "只管理内存中的文本和人工证据。不执行提交代码、不读写真实文件、不调用真实 API。"
    }

def change(state, cmd):
    op = cmd["op"]
    projects = state["projects"]
    if op == "new":
        pid = key(cmd.get("project"), "project")
        require(pid not in projects, "项目已存在")
        require(len(projects) < 15, "项目数已达上限 15")
        projects[pid] = {"title": text_field(cmd.get("title"), "title", 240), "contracts": {}, "tasks": {}}
        return {"project": pid}
    pid = key(cmd.get("project"), "project")
    project = must_exist(projects, pid, "项目")
    if op == "contract":
        name = key(cmd.get("name"), "name")
        actor = key(cmd.get("actor"), "actor")
        spec = text_field(cmd.get("spec"), "spec", 8000)
        if name not in project["contracts"]:
            require(len(project["contracts"]) < 60, "接口数已达上限 60")
            project["contracts"][name] = []
        versions = project["contracts"][name]
        require(len(versions) < 50, "接口版本已达上限 50")
        require(not versions or versions[-1]["spec"] != spec, "接口正文与当前版本相同")
        versions.append({"version": len(versions) + 1, "actor": actor, "spec": spec})
        impacted = [tid for tid, task in sorted(project["tasks"].items()) if name in task["contracts"]]
        return {"contract": name, "version": len(versions), "impacted_tasks": impacted}
    tid = key(cmd.get("task"), "task")
    if op == "task":
        tasks = project["tasks"]
        require(tid not in tasks, "任务已存在")
        require(len(tasks) < 150, "任务数已达上限 150")
        depends = [key(x, "depends") for x in string_list(cmd.get("depends", []), "depends")]
        names = [key(x, "contracts") for x in string_list(cmd.get("contracts", []), "contracts")]
        for d in depends:
            must_exist(tasks, d, "依赖任务")
        pinned = {n: len(must_exist(project["contracts"], n, "接口")) for n in names}
        acceptance = string_list(cmd.get("acceptance"), "acceptance")
        require(acceptance, "至少提供一项明确验收检查")
        task = {"title": text_field(cmd.get("title"), "title", 500), "owner": key(cmd.get("owner"), "owner"), "acceptance": acceptance, "depends": depends, "contracts": pinned, "status": "pending", "submissions": [], "assignments": []}
        tasks[tid] = task
        return {"task": tid, "status": task["status"], "blocked": blockers(project, task)}
    task = must_exist(project["tasks"], tid, "任务")
    actor = key(cmd.get("actor"), "actor")
    if op in ("start", "rebase", "submit", "assign"):
        require(actor == task["owner"], "此操作仅任务 owner 可执行（自报身份）")
    if op == "assign":
        require(task["status"] in ("pending", "working"), "只有 pending/working 任务可交接")
        new_owner = key(cmd.get("new_owner"), "new_owner")
        require(new_owner != actor, "新 owner 与原 owner 相同")
        history = task.get("assignments", [])
        require(len(history) < 50, "交接次数已达上限 50")
        history.append({"from": actor, "to": new_owner, "note": text_field(cmd.get("note"), "note")})
        task["assignments"] = history
        task["owner"] = new_owner
        return {"task": tid, "owner": new_owner, "status": task["status"]}
    if op == "start":
        require(task["status"] == "pending", "只有 pending 任务能 start")
        need_ready(project, task)
        task["status"] = "working"
        return {"task": tid, "status": "working"}
    if op == "rebase":
        changes = outdated(project, task)
        require(changes, "没有接口版本变化")
        for row in changes:
            task["contracts"][row["name"]] = row["current"]
        task["status"] = "pending"
        return {"task": tid, "status": "pending", "rebased": changes}
    if op == "submit":
        require(task["status"] == "working", "只有 working 任务可 submit")
        need_ready(project, task)
        require(len(task["submissions"]) < 40, "提交版本已达上限 40")
        artifacts = cmd.get("artifacts")
        require(isinstance(artifacts, list) and 0 < len(artifacts) <= 10, "artifacts 必须有 1-10 个文本制品")
        items = []
        for a in artifacts:
            require(isinstance(a, dict), "artifact 必须是对象")
            name = text_field(a.get("name"), "artifact.name", 160)
            require(name not in [i["name"] for i in items], "制品名重复")
            items.append({"name": name, "text": text_field(a.get("text"), "artifact.text", 12000)})
        revision = len(task["submissions"]) + 1
        task["submissions"].append({"revision": revision, "actor": actor, "note": text_field(cmd.get("note"), "note"), "artifacts": items, "contract_versions": dict(task["contracts"]), "evidence": [], "review": None})
        task["status"] = "review"
        return {"task": tid, "status": "review", "revision": revision}
    if op == "evidence":
        sub = latest(task, cmd)
        check = cmd.get("check")
        require(check in task["acceptance"], "check 必须等于任务的一项 acceptance")
        verdict = cmd.get("verdict")
        require(verdict in ("pass", "fail"), "verdict 必须是 pass 或 fail")
        require(len(sub["evidence"]) < 100, "证据数已达上限 100")
        sub["evidence"].append({"check": check, "actor": actor, "verdict": verdict, "detail": text_field(cmd.get("detail"), "detail", 6000)})
        return {"task": tid, "revision": sub["revision"], "evidence_count": len(sub["evidence"]), "reported": True}
    if op == "review":
        sub = latest(task, cmd)
        require(actor != sub["actor"], "复核者不得与提交者相同（自报身份）")
        verdict = cmd.get("verdict")
        require(verdict in ("accept", "changes"), "verdict 必须是 accept 或 changes")
        note = text_field(cmd.get("note"), "note")
        if verdict == "accept":
            need_ready(project, task)
            found = {x["check"]: x["verdict"] for x in sub["evidence"]}
            pending = [x for x in task["acceptance"] if found.get(x) != "pass"]
            require(not pending, "以下检查缺少最新 pass 证据: " + ", ".join(pending))
            task["status"] = "done"
        else:
            task["status"] = "working"
        sub["review"] = {"actor": actor, "verdict": verdict, "note": note}
        return {"task": tid, "status": task["status"], "revision": sub["revision"]}
    raise ValueError("未知命令，请 help")

def handle(cmd):
    if cmd.strip() == "help":
        return reply(True, help=help_text())
    try:
        require(len(cmd) <= 80000, "命令过长")
        obj = json.loads(cmd)
        require(isinstance(obj, dict), "命令必须是 JSON 对象")
        op = obj.get("op")
        require(isinstance(op, str), "缺少 op")
    except Exception as e:
        return fail(str(e))
    if op == "help":
        return reply(True, help=help_text())
    raw = yield from memory_read("$app.state")
    if raw.startswith(("Error:", "Illegal:")):
        return fail("无法读取工作台状态: " + raw)
    try:
        state = json.loads(raw)
        require(isinstance(state, dict) and state.get("schema") == 1, "无法识别状态格式")
        if op == "projects":
            return reply(True, rev=state["rev"], projects=[{"project": p, "title": v["title"], "tasks": len(v["tasks"])} for p, v in sorted(state["projects"].items())])
        if op in ("status", "show", "handoff"):
            p = must_exist(state["projects"], key(obj.get("project"), "project"), "项目")
            if op == "status":
                return reply(True, rev=state["rev"], tasks=status(p), contracts={k: len(v) for k, v in p["contracts"].items()})
            if op == "show" and "task" not in obj:
                return reply(True, rev=state["rev"], project=p)
            tid = key(obj.get("task"), "task")
            task = must_exist(p["tasks"], tid, "任务")
            if op == "show":
                return reply(True, rev=state["rev"], task=task, blocked=blockers(p, task))
            contracts = {n: p["contracts"][n][v-1] for n, v in task["contracts"].items()}
            deps = {}
            for d in task["depends"]:
                dt = p["tasks"][d]
                deps[d] = {"status": dt["status"], "submission": dt["submissions"][-1] if dt["submissions"] else None}
            return reply(True, rev=state["rev"], task=task, interfaces=contracts, dependencies=deps, blocked=blockers(p, task))
        require("if_rev" not in obj or (isinstance(obj["if_rev"], int) and not isinstance(obj["if_rev"], bool) and obj["if_rev"] == state["rev"]), "if_rev 已过期，先 status/show 再操作")
        result = change(state, obj)
        state["rev"] += 1
        blob = json.dumps(state, ensure_ascii=False, sort_keys=True)
        require(len(blob) <= 180000, "工作台容量已达 180000 字符；未写入任何变化")
    except Exception as e:
        return fail(str(e))
    saved = yield from memory_write("$app.state", blob)
    if not saved.startswith("Success"):
        return fail("保存失败: " + saved)
    return reply(True, rev=state["rev"], result=result)
