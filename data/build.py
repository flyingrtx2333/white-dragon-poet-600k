import hashlib,json
from pathlib import Path
p=Path(__file__).resolve().parent
pools=json.loads((p/"line-pools.json").read_text(encoding="utf-8"))
rows=[]
for title, lines in pools.items():
    for a in range(4):
        for b in range(4):
            for c in range(4):
                for d in range(4):
                    idx=(a,b,c,d)
                    text="【"+title+"】\n"+"\n".join(lines[i][j] for i,j in enumerate(idx))
                    split="validation" if (a+3*b+5*c+7*d)%8==0 else "train"
                    rows.append(json.dumps(dict(split=split,text=text),ensure_ascii=False))
out=p/"poems.jsonl"
out.write_bytes(("\n".join(rows)+"\n").encode("utf-8"))
print(len(rows),hashlib.sha256(out.read_bytes()).hexdigest())
