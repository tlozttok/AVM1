# AVM PLM.command. The only writable address is $app.state.
def textarg(c,k,n=1000):
    v=c.get(k)
    if not isinstance(v,str) or not v.strip() or len(v)>n:
        raise ValueError("missing or oversized text: "+k)
    return v.strip()

def getpost(s,p):
    if p not in s["posts"]:
        raise ValueError("unknown post: "+str(p))
    return s["posts"][p]

def canonical(s,p):
    for i in range(len(s["posts"])+1):
        t=getpost(s,p)
        if not t["merged_into"]:
            return p
        p=t["merged_into"]
    raise ValueError("invalid merge cycle")

def family(s,p):
    return [k for k in s["posts"] if canonical(s,k)==p]

def replies(s,f):
    return [r for r in s["replies"].values() if r["post"] in f and not r["hidden"] and not s["posts"][r["post"]]["hidden"]]

def digest(s,p):
    t=getpost(s,p)
    return {"id":p,"title":t["title"],"kind":t["kind"],"author":t["author"],"status":t["status"],"ref":t["ref"],"comments":len(replies(s,family(s,p)))}

def active(s,p):
    t=getpost(s,p)
    if t["hidden"] or t["merged_into"]:
        raise ValueError("thread hidden or merged; canonical="+canonical(s,p))
    return t

def page(c,items):
    off=c.get("offset",0)
    n=c.get("limit",15)
    if isinstance(off,bool) or not isinstance(off,int) or off<0 or isinstance(n,bool) or not isinstance(n,int) or not 1<=n<=30:
        raise ValueError("offset>=0 and limit=1..30 required")
    return {"total":len(items),"offset":off,"items":items[off:off+n]}

def cut(s,c):
    op=textarg(c,"action",20)
    if op=="help":
        return False,{"read":["browse","show","audit","help"],"write":["post","reply","status","merge","hide","restore"],"kinds":["question","solution","thought","dialogue"],"limits":"100 posts, 300 replies, 800 mutations, state 360000 characters"}
    if op=="browse":
        q=c.get("query","")
        if not isinstance(q,str) or len(q)>200:
            raise ValueError("invalid query")
        rows=[]
        for p,t in reversed(list(s["posts"].items())):
            if t["hidden"] or t["merged_into"] or c.get("kind",t["kind"])!=t["kind"] or c.get("status",t["status"])!=t["status"]:
                continue
            if q.casefold() not in (t["title"]+" "+t["body"]).casefold():
                continue
            rows.append(digest(s,p))
        return False,page(c,rows)
    if op=="show":
        p=textarg(c,"id",16)
        root=canonical(s,p)
        t=getpost(s,root)
        if getpost(s,p)["hidden"] or t["hidden"]:
            raise ValueError("hidden thread")
        f=family(s,root)
        return False,{"canonical":root,"requested":p,"post":t,"merged_sources":[{"id":k,"title":s["posts"][k]["title"],"body":s["posts"][k]["body"]} for k in f if k!=root and not s["posts"][k]["hidden"]],"replies":page(c,replies(s,f))}
    if op=="audit":
        return False,page(c,list(reversed(s["history"])))
    if op not in ("post","reply","status","merge","hide","restore"):
        raise ValueError("unknown action: "+op)
    if "if_rev" in c and (isinstance(c["if_rev"],bool) or not isinstance(c["if_rev"],int) or c["if_rev"]!=s["rev"]):
        raise ValueError("revision conflict")
    if s["rev"]>=800:
        raise ValueError("board mutation limit reached")
    author=textarg(c,"author",48)
    seq=s["rev"]+1
    log={"seq":seq,"action":op,"author":author}
    if op=="post":
        if len(s["posts"])>=100:
            raise ValueError("post limit reached")
        title=textarg(c,"title",120)
        body=textarg(c,"body",2400)
        kind=c.get("kind","question")
        if kind not in ("question","solution","thought","dialogue"):
            raise ValueError("unsupported kind")
        ref=c.get("ref","")
        if ref:
            if not isinstance(ref,str) or ref not in s["posts"] or getpost(s,ref)["hidden"]:
                raise ValueError("reference must be a visible post ID")
        members=c.get("members",[])
        if kind=="dialogue":
            if not isinstance(members,list) or len(members)!=2 or not all(isinstance(v,str) and v.strip()==v and 0<len(v)<=48 for v in members) or members[0]==members[1] or author not in members:
                raise ValueError("dialogue needs exactly two distinct members including author")
        elif members!=[]:
            raise ValueError("members only for dialogue")
        p="P"+str(len(s["posts"])+1)
        s["posts"][p]={"id":p,"seq":seq,"kind":kind,"status":"open","title":title,"body":body,"author":author,"ref":ref,"members":members,"hidden":False,"merged_into":""}
        log["id"]=p
    elif op=="reply":
        p=textarg(c,"post",16)
        t=active(s,p)
        if "parent" in c or "reply_to" in c:
            raise ValueError("flat replies only; open a post with ref instead")
        if t["kind"]=="dialogue" and author not in t["members"]:
            raise ValueError("author not in dialogue pair")
        if len(s["replies"])>=300:
            raise ValueError("reply limit reached")
        rid="R"+str(len(s["replies"])+1)
        s["replies"][rid]={"id":rid,"post":p,"seq":seq,"author":author,"body":textarg(c,"body",1200),"hidden":False}
        log["id"]=rid
        log["post"]=p
    elif op=="status":
        p=textarg(c,"id",16)
        t=active(s,p)
        v=textarg(c,"value",16)
        if v not in ("open","resolved") or v==t["status"]:
            raise ValueError("status must change to open or resolved")
        t["status"]=v
        log.update({"id":p,"value":v,"reason":textarg(c,"reason",200)})
    elif op=="merge":
        a=textarg(c,"source",16)
        b=textarg(c,"target",16)
        if a==b:
            raise ValueError("cannot merge into itself")
        x=active(s,a)
        y=active(s,b)
        if "dialogue" in (x["kind"],y["kind"]):
            raise ValueError("dialogue threads cannot be merged")
        x["merged_into"]=b
        log.update({"id":a,"target":b,"reason":textarg(c,"reason",200)})
    else:
        k=textarg(c,"id",16)
        item=s["posts"].get(k) or s["replies"].get(k)
        if item is None or item["hidden"]==(op=="hide"):
            raise ValueError("item absent or visibility unchanged")
        item["hidden"]=op=="hide"
        log.update({"id":k,"reason":textarg(c,"reason",200)})
    s["rev"]=seq
    s["history"].append(log)
    return True,log

def handle(cmd):
    try:
        c={"action":"help"} if cmd.strip()=="help" else json.loads(cmd)
        if not isinstance(c,dict):
            raise ValueError("JSON object required")
        raw=yield from memory_read("$app.state")
        if raw.startswith(("Error:","Illegal:")):
            raise ValueError("state not readable")
        s=json.loads(raw)
        changed,out=cut(s,c)
        if changed:
            data=json.dumps(s,ensure_ascii=False)
            if len(data)>360000:
                raise ValueError("board storage limit reached")
            result=yield from memory_write("$app.state",data)
            if not result.startswith("Success"):
                raise ValueError("state write failed: "+result)
        return json.dumps({"ok":True,"rev":s["rev"],"result":out},ensure_ascii=False)
    except Exception as e:
        return json.dumps({"ok":False,"error":str(e)},ensure_ascii=False)
