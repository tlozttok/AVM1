"""Research Desk: persistent evidence register and experiment notebook."""
_LIMIT = 200
_STATE_LIMIT = 250000
_MUTATIONS = (
    "project_add", "evidence_add", "hypothesis_add", "experiment_plan",
    "experiment_result", "review_add", "conclusion_add",
)
_KINDS = ("project", "evidence", "hypothesis", "experiment", "review", "conclusion")
_PREFIX = {"project":"P", "evidence":"E", "hypothesis":"H",
           "experiment":"X", "review":"R", "conclusion":"C"}

def _dump(obj):
    return json.dumps(obj, ensure_ascii=False)

def _err(message):
    return _dump({"ok":False, "error":str(message)})

def _text(d, key, maximum=2000, optional=False):
    val = d.get(key, "")
    if not isinstance(val, str):
        raise ValueError(key + " 必须是文本")
    val = val.strip()
    if not val and not optional:
        raise ValueError("缺少 " + key)
    if len(val) > maximum:
        raise ValueError(key + " 过长（上限 " + str(maximum) + " 字符）")
    return val

def _choice(d, key, values):
    val = _text(d, key, 80)
    if val not in values:
        raise ValueError(key + " 可选值: " + ", ".join(values))
    return val

def _record(state, ident, kind=None, project=None):
    if not isinstance(ident, str):
        raise ValueError("记录 ID 必须是字符串")
    obj = state["records"].get(ident)
    if obj is None or (kind is not None and obj["kind"] != kind):
        raise ValueError("未找到匹配记录 " + ident)
    if project is not None and obj["project"] != project:
        raise ValueError("不能引用其他课题记录 " + ident)
    return obj

def _refs(state, d, key, kind, project, min_items=0):
    ids = d.get(key, [])
    if not isinstance(ids, list) or len(ids) < min_items or len(ids) > 24:
        raise ValueError(key + " 需要 " + str(min_items) + "..24 个 ID 的数组")
    seen = []
    for ident in ids:
        _record(state, ident, kind, project)
        if ident in seen:
            raise ValueError(key + " 内有重复 ID " + ident)
        seen.append(ident)
    return seen

def _project(state, d):
    ident = _text(d, "project", 40)
    _record(state, ident, "project")
    return ident

def _append(state, kind, project, fields):
    if len(state["records"]) >= _LIMIT:
        raise ValueError("记录已达容量上限；请导出后建立另一个工作区")
    ident = _PREFIX[kind] + str(state["next_id"])
    state["next_id"] += 1
    record = {"id":ident, "kind":kind, "project":project or ident,
              "created_revision":state["revision"] + 1}
    record.update(fields)
    state["records"][ident] = record
    return record

def _mutate(state, action, d):
    if action == "project_add":
        return _append(state, "project", None, {
            "title":_text(d,"title",200),
            "question":_text(d,"question"),
            "scope":_text(d,"scope",2000,True)
        })
    project = _project(state, d)
    if action == "evidence_add":
        return _append(state,"evidence",project,{
            "source_type":_choice(d,"source_type",
                ("paper","dataset","code","observation","note","other")),
            "locator":_text(d,"locator",500),
            "summary":_text(d,"summary"),
            "limitations":_text(d,"limitations"),
            "accessed":_text(d,"accessed",100,True),
            "provenance":"operator_supplied_unverified"
        })
    if action == "hypothesis_add":
        return _append(state,"hypothesis",project,{
            "claim":_text(d,"claim"),
            "test":_text(d,"test"),
            "falsifier":_text(d,"falsifier"),
            "basis":_refs(state,d,"basis","evidence",project)
        })
    if action == "experiment_plan":
        hyp = _record(state,_text(d,"hypothesis",40),"hypothesis",project)
        return _append(state,"experiment",project,{
            "hypothesis":hyp["id"],
            "title":_text(d,"title",200),
            "method":_text(d,"method"),
            "comparison":_text(d,"comparison"),
            "metric":_text(d,"metric"),
            "expected":_text(d,"expected"),
            "protocol_version":_text(d,"protocol_version",80,True),
            "status":"planned"
        })
    if action == "experiment_result":
        exp = _record(state,_text(d,"experiment",40),"experiment",project)
        if exp["status"] != "planned":
            raise ValueError("实验已记录结果；如需复测请建立新计划")
        result = {
            "outcome":_choice(d,"outcome",("observed","failed","inconclusive")),
            "observation":_text(d,"observation"),
            "deviation":_text(d,"deviation"),
            "evidence":_refs(state,d,"evidence","evidence",project),
            "recorded_revision":state["revision"] + 1
        }
        exp["status"] = "recorded"
        exp["result"] = result
        return exp
    if action == "review_add":
        hyp = _record(state,_text(d,"hypothesis",40),"hypothesis",project)
        experiments = _refs(state,d,"experiments","experiment",project)
        for ident in experiments:
            exp = _record(state,ident,"experiment",project)
            if exp["hypothesis"] != hyp["id"] or exp["status"] != "recorded":
                raise ValueError("复核只能引用该假设已记录结果的实验 " + ident)
        support = _refs(state,d,"support","evidence",project)
        contradict = _refs(state,d,"contradict","evidence",project)
        if any(e in contradict for e in support):
            raise ValueError("同一证据不能同时作为支持与反对项；请拆分论据")
        verdict = _choice(d,"verdict",("supports","challenges","mixed","insufficient"))
        if verdict != "insufficient" and not (experiments or support or contradict):
            raise ValueError("非证据不足的判断须关联证据或已记录实验")
        if verdict == "supports" and not (support or experiments):
            raise ValueError("支持判断缺少支持证据或实验")
        if verdict == "challenges" and not (contradict or experiments):
            raise ValueError("反对判断缺少反证或实验")
        if verdict == "mixed" and not (experiments or (support and contradict)):
            raise ValueError("混合判断需实验或两类相反证据")
        return _append(state,"review",project,{
            "hypothesis":hyp["id"], "experiments":experiments,
            "support":support,"contradict":contradict,
            "verdict":verdict,
            "reasoning":_text(d,"reasoning"),
            "alternative":_text(d,"alternative"),
            "next_check":_text(d,"next_check"),
            "reviewer":_text(d,"reviewer",120),
            "provenance":"operator_supplied_review"
        })
    if action == "conclusion_add":
        reviews = _refs(state,d,"reviews","review",project,1)
        return _append(state,"conclusion",project,{
            "reviews":reviews, "statement":_text(d,"statement"),
            "uncertainty":_text(d,"uncertainty"),
            "next_step":_text(d,"next_step"),
            "status":"provisional"
        })
    raise ValueError("未知写入操作")

def _ordered(state, project="", kind=""):
    result = []
    for record in state["records"].values():
        if project and record["project"] != project:
            continue
        if kind and record["kind"] != kind:
            continue
        result.append(record)
    return sorted(result, key=lambda item:item["created_revision"])

def _summary(state, project):
    records = _ordered(state,project)
    counts = {k:0 for k in _KINDS}
    hypotheses = []
    conclusions = []
    pending = []
    for rec in records:
        counts[rec["kind"]] += 1
        if rec["kind"] == "hypothesis":
            reviews = [r for r in records if r["kind"] == "review"
                       and r["hypothesis"] == rec["id"]]
            latest = reviews[-1] if reviews else None
            hypotheses.append({
                "id":rec["id"],"claim":rec["claim"],
                "review_count":len(reviews),
                "latest_review":latest["id"] if latest else None,
                "latest_verdict":latest["verdict"] if latest else "unreviewed"
            })
        if rec["kind"] == "experiment" and rec["status"] == "planned":
            pending.append({"id":rec["id"],"title":rec["title"]})
        if rec["kind"] == "conclusion":
            conclusions.append({
                "id":rec["id"],"statement":rec["statement"],
                "uncertainty":rec["uncertainty"],"next_step":rec["next_step"]
            })
    return {"project":_record(state,project,"project"),"counts":counts,
            "hypotheses":hypotheses,"pending_experiments":pending,
            "conclusions":conclusions,"revision":state["revision"]}

def _query(state, action, d):
    rev = state["revision"]
    if action == "get":
        return {"ok":True,"revision":rev,
                "record":_record(state,_text(d,"id",40))}
    if action == "summary":
        return {"ok":True,"summary":_summary(state,_project(state,d))}
    project = _text(d,"project",40,True)
    if project:
        _record(state,project,"project")
    kind = _text(d,"kind",30,True)
    if kind and kind not in _KINDS:
        raise ValueError("未知记录类型 " + kind)
    records = _ordered(state,project,kind)
    if action == "export":
        return {"ok":True,"revision":rev,"records":records,
                "provenance":"所有内容由使用者登记；未独立验证"}
    if action == "search":
        query = _text(d,"query",250).casefold()
        records = [r for r in records if query in _dump(r).casefold()]
    elif action != "list":
        raise ValueError("未知 action " + action)
    offset = d.get("offset",0)
    limit = d.get("limit",20)
    if (not isinstance(offset,int) or isinstance(offset,bool) or offset < 0
        or not isinstance(limit,int) or isinstance(limit,bool)
        or limit < 1 or limit > 50):
        raise ValueError("offset 必须非负；limit 为 1..50 的整数")
    return {"ok":True,"revision":rev,"total":len(records),
            "offset":offset,"records":records[offset:offset+limit]}

_HELP = {
    "ok":True,"name":"researchdesk","input":"JSON 对象 action；也接受 help/list",
    "commands":{
      "project_add":"title, question, [scope]",
      "evidence_add":"project, source_type, locator, summary, limitations, [accessed]",
      "hypothesis_add":"project, claim, test, falsifier, [basis]",
      "experiment_plan":"project, hypothesis, title, method, comparison, metric, expected, [protocol_version]",
      "experiment_result":"project, experiment, outcome(observed/failed/inconclusive), observation, deviation, [evidence]",
      "review_add":"project, hypothesis, verdict(supports/challenges/mixed/insufficient), [experiments/support/contradict], reasoning, alternative, next_check, reviewer",
      "conclusion_add":"project, reviews, statement, uncertainty, next_step",
      "get":"id","summary":"project",
      "list":"[project], [kind], [offset], [limit]",
      "search":"query, [project], [kind], [offset], [limit]",
      "export":"[project], [kind]"
    },
    "notice":"证据、复核、结论皆为人工登记；本程序不联网，不替代同行评议。"
}

def handle(cmd):
    cmd = cmd.strip()
    if cmd == "help" or not cmd:
        return _dump(_HELP)
    if len(cmd) > 30000:
        return _err("输入过长")
    try:
        d = {"action":"list"} if cmd == "list" else json.loads(cmd)
        if not isinstance(d,dict):
            return _err("命令必须是 JSON 对象")
        action = _text(d,"action",40)
        if action == "help":
            return _dump(_HELP)
        raw = yield from memory_read("$app.state")
        if not isinstance(raw,str) or raw.startswith(("Error:","Illegal:")):
            return _err("读取研究状态失败: " + str(raw))
        state = json.loads(raw)
        if (not isinstance(state,dict) or state.get("schema") != 1
            or not isinstance(state.get("records"),dict)
            or not isinstance(state.get("revision"),int)
            or not isinstance(state.get("next_id"),int)):
            return _err("研究状态版本/结构不匹配")
        if action not in _MUTATIONS:
            return _dump(_query(state,action,d))
        expected = d.get("expected_revision",state["revision"])
        if (not isinstance(expected,int) or isinstance(expected,bool)
            or expected != state["revision"]):
            return _err("研究状态 revision 冲突；请重新查看记录后重试")
        record = _mutate(state,action,d)
        state["revision"] += 1
        payload = _dump(state)
        if len(payload) > _STATE_LIMIT:
            return _err("研究状态过大；本次未写入")
        response = yield from memory_write("$app.state",payload)
        if not isinstance(response,str) or not response.startswith("Success"):
            return _err("提交失败: " + str(response))
        return _dump({"ok":True,"revision":state["revision"],
                      "record":record})
    except (ValueError,KeyError,TypeError) as exc:
        return _err(str(exc))
