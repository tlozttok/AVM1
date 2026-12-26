"""A formatting hint only, never supply a missing seal."""


def handle(view):
    name = view["params"]["desk"]
    if view["source"]["path"] != name or view["facts"]["ref"] != "$" + name + ".order":
        return {}
    try:
        doc = json.loads(view["facts"]["content"])
        if isinstance(doc, dict) and isinstance(doc.get("copy"), dict):
            return {}
    except ValueError:
        pass
    return {"notify": ["登记格式有误，查 $" + name + ".copy 后可更正。"]}
