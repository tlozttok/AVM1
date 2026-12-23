# StoryRoom — guest program. No host APIs.
# Scenario schema: rooms/facts/flags/visibility/actors/actions. State is one JSON leaf.
def _json(x):
    return json.dumps(x, ensure_ascii=False)

def _error(message):
    return {"ok": False, "error": message}

def _iserror(text):
    return not isinstance(text, str) or text.startswith(("Error:", "Illegal:", "错误:"))

def _text(value, limit=400):
    return isinstance(value, str) and 0 < len(value) <= limit

def _id(value):
    return isinstance(value, str) and 0 < len(value) <= 40 and all(
        ch in "abcdefghijklmnopqrstuvwxyz0123456789_" for ch in value
    )

def _items(mapping, title, maximum):
    if not isinstance(mapping, dict) or len(mapping) < 1 or len(mapping) > maximum:
        raise ValueError(title + " 必须为 1.." + str(maximum) + " 项对象")
    for key in mapping:
        if not _id(key):
            raise ValueError(title + " 的标识无效：" + str(key))
    return mapping

def _keys_list(values, known, title, maximum):
    if not isinstance(values, list) or len(values) > maximum:
        raise ValueError(title + " 必须是有界列表")
    if any(not isinstance(v, str) or v not in known for v in values):
        raise ValueError(title + " 包含未知标识")
    if len(set(values)) != len(values):
        raise ValueError(title + " 不允许重复标识")
    return values

def _check_world(w):
    if not isinstance(w, dict) or not _text(w.get("title"), 80):
        raise ValueError("缺少 title")
    if set(w) - {"title","default_actor","rooms","facts","flags","actors","actions"}:
        raise ValueError("场景存在未定义字段")
    rooms = _items(w.get("rooms"), "rooms", 16)
    facts = _items(w.get("facts"), "facts", 40)
    flags = w.get("flags", {})
    if not isinstance(flags, dict) or len(flags) > 32:
        raise ValueError("flags 必须是最多32项的对象")
    for room in rooms.values():
        if not _text(room):
            raise ValueError("房间描述无效")
    for fact in facts.values():
        if not _text(fact):
            raise ValueError("事实内容无效")
    for k,v in flags.items():
        if not _id(k) or not isinstance(v, bool):
            raise ValueError("flags 必须是标识-布尔值映射")
    actors = _items(w.get("actors"), "actors", 12)
    if not isinstance(w.get("default_actor"), str) or w["default_actor"] not in actors:
        raise ValueError("default_actor 必须属于 actors")
    for a in actors.values():
        if not isinstance(a, dict) or set(a) != {"name","role","room","knows"}:
            raise ValueError("actors 项须有 name, role, room, knows")
        if not _text(a["name"],80) or not _text(a["role"],500) or not isinstance(a["room"], str) or a["room"] not in rooms:
            raise ValueError("角色名称/设定/位置无效")
        _keys_list(a["knows"], facts, "knows", 40)
    actions = _items(w.get("actions"), "actions", 60)
    for a in actions.values():
        if not isinstance(a, dict) or set(a) - {"actor","room","label","summary","need_flags","need_facts","set_flags","learn","move"}:
            raise ValueError("actions 项存在未定义字段")
        if not isinstance(a.get("actor"), str) or a["actor"] not in actors:
            raise ValueError("action actor 未定义")
        if not isinstance(a.get("room"), str) or a["room"] not in rooms:
            raise ValueError("action room 未定义")
        if not _text(a.get("label"),100) or not _text(a.get("summary"),300):
            raise ValueError("action label/summary 无效")
        for key in ["need_flags", "set_flags"]:
            values = a.get(key,{})
            if not isinstance(values, dict) or any(k not in flags or not isinstance(v,bool) for k,v in values.items()):
                raise ValueError(key+" 含未知 flag 或非布尔值")
        _keys_list(a.get("need_facts",[]), facts, "need_facts", 40)
        learn = a.get("learn",{})
        if not isinstance(learn,dict) or any(k not in actors for k in learn):
            raise ValueError("learn 必须是角色标识到事实列表的对象")
        for v in learn.values():
            _keys_list(v, facts, "learn",40)
        move = a.get("move",{})
        if not isinstance(move, dict) or any(k not in actors or not isinstance(v,str) or v not in rooms for k,v in move.items()):
            raise ValueError("move 必须是角色→房间映射")
    return w

def _new(w):
    _check_world(w)
    return {"schema": 1, "world": w, "turn": 0, "flags": dict(w["flags"]), 
            "actors": {k: {"room":v["room"], "knows":list(v["knows"])} for k,v in w["actors"].items()},
            "history": []}

def _actor(s, cmd):
    a = cmd.get("actor", s["world"]["default_actor"])
    if not isinstance(a,str) or a not in s["actors"]:
        raise ValueError("角色不存在")
    return a

def _available(s, actor, action):
    if action["actor"] != actor or s["actors"][actor]["room"] != action["room"]:
        return False
    if any(s["flags"].get(k) != v for k,v in action.get("need_flags",{}).items()):
        return False
    return all(k in s["actors"][actor]["knows"] for k in action.get("need_facts",[]))

def _witnesses(s, room):
    return sorted(k for k,v in s["actors"].items() if v["room"] == room)

def _recent(s, actor, limit=12):
    return [{k:v for k,v in e.items() if k != "witnesses"} for e in s["history"] if actor in e["witnesses"]][-limit:]

def _view(s, actor, packet=False):
    w = s["world"]
    current = s["actors"][actor]
    room = current["room"]
    r = {"ok": True, "world": w["title"], "turn": s["turn"], "actor": actor,
         "name":w["actors"][actor]["name"], "role": w["actors"][actor]["role"],
         "room":room, "scene":w["rooms"][room],
         "present":[{"actor":k,"name":w["actors"][k]["name"]} for k in _witnesses(s,room)],
         "known_facts":{k:w["facts"][k] for k in sorted(current["knows"])},
         "available_actions":[{"id":k,"label":v["label"]} for k,v in sorted(w["actions"].items()) if _available(s, actor, v)]}
    if packet:
        r["recent_visible_events"] = _recent(s,actor)
        r["instruction"] = ("你只扮演当前角色；仅使用此包中已知事实和可见事件。说话不等于世界事实。"
                            "每次只提出一个动作（act）或一句话（say）或分享一项事实（tell），然后等待实际执行结果。"
                            "不能执行不在 available_actions 中的动作；不能替其他角色决定，不自行宣称状态已改变。")
    return r

def _append(s, actor, kind, text, witnesses, extra=None):
    s["turn"] += 1
    e = {"turn":s["turn"],"actor":actor,"kind":kind,"text":text,"witnesses":sorted(set(witnesses+[actor]))}
    if extra is not None:
        e.update(extra)
    s["history"].append(e)
    # bounded history; turn numbers continue increasing.
    s["history"] = s["history"][-80:]
    return {"ok":True, "turn":s["turn"], "event":{k:v for k,v in e.items() if k!="witnesses"}}

def _learn(s, actor, fact):
    known = s["actors"][actor]["knows"]
    if fact not in known:
        known.append(fact)

def _action(s, actor, cmd):
    a = cmd.get("action")
    if not isinstance(a,str) or a not in s["world"]["actions"] or not _available(s,actor,s["world"]["actions"][a]):
        # Do not leak hidden prerequisites or hidden action labels.
        return _error("当前角色不可执行该动作；请先 look")
    spec = s["world"]["actions"][a]
    witnesses = _witnesses(s, s["actors"][actor]["room"])
    s["flags"].update(spec.get("set_flags",{}))
    for k, room in spec.get("move",{}).items():
        s["actors"][k]["room"] = room
        witnesses.append(k)
    for k, facts in spec.get("learn",{}).items():
        for fact in facts:
            _learn(s,k,fact)
    result = _append(s, actor, "act", spec["summary"], witnesses, {"action":a})
    result["view"] = _view(s,actor)
    return result

def _speech(s, actor, cmd, op):
    target = cmd.get("to")
    if not isinstance(target,str) or target not in s["actors"] or target == actor:
        return _error("必须指定另一个角色 to")
    room = s["actors"][actor]["room"]
    if s["actors"][target]["room"] != room:
        return _error("双方不在同一地点，不能交谈")
    if op == "tell":
        fact = cmd.get("fact")
        if not isinstance(fact,str) or fact not in s["actors"][actor]["knows"]:
            return _error("该角色不知道此事实")
        # A fact shared to one recipient is private for knowledge and transcript.
        _learn(s,target,fact)
        return _append(s,actor,"tell",s["world"]["facts"][fact],[target],{"to":target,"fact":fact})
    text = cmd.get("text")
    if not _text(text,400):
        return _error("say.text 必须是 1..400 字符")
    # Free dialogue is recorded, not canonical world truth. Private to recipient.
    return _append(s,actor,"say",text,[target],{"to":target})

def _parse(cmd):
    cmd = cmd.strip()
    if cmd == "" or cmd == "help":
        return {"op":"help"}
    if cmd in ["look","history","packet"]:
        return {"op":cmd}
    if cmd.startswith("act "):
        return {"op":"act","action":cmd[4:].strip()}
    if cmd.startswith("view "):
        return {"op":"look","actor":cmd[5:].strip()}
    parsed = json.loads(cmd)
    if not isinstance(parsed,dict):
        raise ValueError("请输入 JSON 对象或 help")
    return parsed

def _help():
    return {"ok":True,"name":"StoryRoom","commands":{
        "look":"look 或 {\"op\":\"look\",\"actor\":\"traveler\"} — 可见场景、已知事实、可选动作",
        "packet":"{\"op\":\"packet\",\"actor\":\"ship_ai\"} — 给扮演该角色的 AI 的有限上下文",
        "act":"{\"op\":\"act\",\"actor\":\"traveler\",\"action\":\"inspect_console\",\"expected_turn\":0} — 执行一个动作",
        "say":"{\"op\":\"say\",\"actor\":\"traveler\",\"to\":\"ship_ai\",\"text\":\"你好\"} — 私下对话，不改变事实",
        "tell":"{\"op\":\"tell\",\"actor\":\"ship_ai\",\"to\":\"traveler\",\"fact\":\"last_dock\"} — 已知事实的可靠共享",
        "history":"{\"op\":\"history\",\"actor\":\"traveler\"} — 最近可见事件（最多80条）",
        "new":"{\"op\":\"new\",\"confirm\":true} — 明确另开游戏，或提供 world 对象自定义场景",
        "notes":"角色选择是操作员的游戏控制权，不是身份鉴权。单实例运行。expected_turn 用于防止旧指令重复执行。"}}

def handle(cmd):
    try:
        c = _parse(cmd)
    except Exception:
        return _json(_error("命令格式无效；请输入 help"))
    op = c.get("op")
    if op == "help":
        return _json(_help())
    raw = yield from memory_read("$app.state")
    if _iserror(raw):
        return _json(_error("无法读取游戏状态：" + str(raw)))
    try:
        s = json.loads(raw)
        if op == "new":
            if c.get("confirm") is not True:
                return _json(_error("new 会覆盖现存故事，须 confirm:true"))
            if "world" in c:
                s = _new(c["world"])
            else:
                wraw = yield from memory_read("$app.template")
                if _iserror(wraw):
                    return _json(_error("无法读取默认场景：" + str(wraw)))
                s = _new(json.loads(wraw))
            result = _view(s,s["world"]["default_actor"])
        else:
            if s.get("schema") != 1:
                return _json(_error("状态版本不支持"))
            a = _actor(s,c)
            if op == "look":
                return _json(_view(s,a))
            if op == "packet":
                return _json(_view(s,a,True))
            if op == "history":
                return _json({"ok":True,"actor":a,"turn":s["turn"],"events":_recent(s,a,80)})
            if op not in ["act","tell","say"]:
                return _json(_error("未知命令；请输入 help"))
            if "expected_turn" in c and (isinstance(c["expected_turn"],bool) or not isinstance(c["expected_turn"],int) or c["expected_turn"] != s["turn"]):
                return _json(_error("旧的 expected_turn，当前回合："+str(s["turn"])))
            if op == "act":
                result = _action(s,a,c)
            else:
                result = _speech(s,a,c,op)
            if not result["ok"]:
                return _json(result)
        encoded = _json(s)
        if len(encoded) > 160000:
            return _json(_error("故事状态超过容量，场景或记录过大"))
    except Exception as e:
        return _json(_error("故事数据或命令无效："+str(e)))
    wrote = yield from memory_write("$app.state",encoded)
    if _iserror(wrote):
        return _json(_error("状态未确认提交："+str(wrote)))
    return _json(result)
