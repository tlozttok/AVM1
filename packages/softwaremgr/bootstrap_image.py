"""Create a standalone, offline-only AVM package-manager image. Never edits base."""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent.parent

def S(v):
    return {"kind":"str","value":v}

def D(v, ctrl=None):
    node = {"kind":"dict","value":v}
    if ctrl is not None:
        node["ctrl"] = ctrl
    return node

def build_image(repo_root=None):
    repo_root = Path(repo_root or PROJECT).resolve()
    manager = json.loads((HERE/"data.json").read_text(encoding="utf-8"))
    assert manager["value"]["program"]["value"]["content"]["value"] == (HERE/"manager.py").read_text(encoding="utf-8"), "manager source/data.json differ"
    boot = 'def handle(cmd):\n    result = yield from create_cmd(system_ref="$MEM.home.softwaremgr.program", para_ref="$MEM.home.softwaremgr.para", member_name="softwaremgr")\n    if not result.startswith("Success created: "):\n        return result\n    gate = yield from listen_event(action="final", op="send_instruction", phase="request", target="softwaremgr", handler_ref="$MEM.home.softwaremgr.inbound_guard")\n    if gate.startswith(("Error:", "Illegal:")):\n        yield from close_conversation(target="softwaremgr")\n        return "startup failed: " + gate\n    return "softwaremgr ready: kernel-only management ingress; " + gate\n'
    model_para = "$MEM.home.softwaremgr.para"
    manager["value"]["bootstrap"] = D({"content":S(boot)},{"type":"python"})
    return {
        "meta":{"name":"softwaremgr-offline","version":1,"description":"Standalone AVM guest package manager; deterministic user apps only","instruction_budget":1500,"snapshot_every":200},
        "mem":{"home":D({"softwaremgr":manager,"installed":D({})})},
        "devices":[{"path":"pkgrepo","file":str(PROJECT/"images/devices/pkg_repo.py"),
                    "class":"PackageRepoDevice","args":{"root":str(repo_root)}}],
        "para_ref":model_para,
        "init":{"name":"bootstrap","system_ref":"$MEM.home.softwaremgr.bootstrap","para_ref":model_para,"user":"boot"},
        "journal_to":"out/softwaremgr.journal",
        "snapshot_to":"out/softwaremgr.snapshot.json",
        "persist_to":"out/softwaremgr.mem.json",
    }

def provider_config():
    return {
        "version":1,
        "providers":[{"id":"offline","api_key_env":"AVM_OFFLINE_KEY",
            "interfaces":{"chat":{"base_url":"http://127.0.0.1:9/v1","models":["offline-never-called"]}}}]
    }

def emit(output, repo_root=None):
    output = Path(output).resolve()
    config = output.with_suffix(".providers.json")
    if output.exists() or config.exists():
        raise FileExistsError("output or provider config already exists; use new folder")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(build_image(repo_root),ensure_ascii=False,indent=2),encoding="utf-8")
    config.write_text(json.dumps(provider_config(),ensure_ascii=False,indent=2),encoding="utf-8")
    return output, config

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",required=True,help="new image path in its own directory")
    parser.add_argument("--repo-root",help="optional repository root containing packages/<name>")
    args=parser.parse_args()
    image, config=emit(args.output,args.repo_root)
    print("Image:",image)
    print("Offline providers:",config)
    print("PowerShell: $env:AVM_OFFLINE_KEY='not-a-real-key'; python -m avm.console",str(image),"--llm-config",str(config),"--port 8703 --mode auto")
if __name__=="__main__":
    main()
