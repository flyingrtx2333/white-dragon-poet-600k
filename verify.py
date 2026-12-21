"""Verify the released checkpoint, corpus, and raw CPU sample."""
import hashlib
import json
import torch
from poet import Poet, ROOT, sample
torch.set_num_threads(2)
checkpoint=ROOT/"poet-600k.pt"
assert hashlib.sha256(checkpoint.read_bytes()).hexdigest()=="e42dbf886e8c3e94d39f6af20c5295a052095fb1a98ea83bc5174be4dfd98143"
assert hashlib.sha256((ROOT/"data/poems.jsonl").read_bytes()).hexdigest()=="156009baf5fb32d9e1f2b6157845d8901b2b7bc3d2591bf13ab50d2c94af91b1"
data=torch.load(checkpoint,map_location="cpu",weights_only=True)
model=Poet()
model.load_state_dict(data["state_dict"],strict=True)
assert sum(p.numel() for p in model.parameters() if p.requires_grad)==600000
row=json.loads((ROOT/"sample.json").read_text(encoding="utf-8"))
raw=sample(model,data["vocab"],data["active"],row["title"],row["seed"])
assert raw==row["text"],repr(raw)
poems=[json.loads(x)["text"].split("\n",1)[1] for x in (ROOT/"data/poems.jsonl").read_text(encoding="utf-8").splitlines()]
assert raw not in poems
known={line for poem in poems for line in poem.splitlines()}
assert sum(line in known for line in raw.splitlines())==3
print("OK: checkpoint and corpus checksums; 600000 trainable parameters; raw sample reproduced.")
