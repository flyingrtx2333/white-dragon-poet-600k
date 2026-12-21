import argparse, json, math, platform, random, time
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

ROOT=Path(__file__).resolve().parent
D,V,T,HEADS,WIDTH=96,769,128,4,476
SPECIAL=["<pad>","<bos>","<eos>","<unk>"]

class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.n1=nn.RMSNorm(D)
        self.n2=nn.RMSNorm(D)
        self.qkv=nn.Linear(D,3*D,bias=False)
        self.out=nn.Linear(D,D,bias=False)
        self.up=nn.Linear(D,WIDTH,bias=False)
        self.down=nn.Linear(WIDTH,D,bias=False)
    def forward(self,x):
        b,t,d=x.shape
        q,k,v=self.qkv(self.n1(x)).reshape(b,t,3,HEADS,D//HEADS).permute(2,0,3,1,4).unbind(0)
        y=F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x=x+self.out(y.transpose(1,2).reshape(b,t,d))
        return x+self.down(F.gelu(self.up(self.n2(x)),approximate="tanh"))

class Poet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(V,D)
        self.pos=nn.Embedding(T,D)
        self.blocks=nn.Sequential(*(Block() for _ in range(4)))
        self.norm=nn.RMSNorm(D)
        for layer in self.modules():
            if isinstance(layer,(nn.Embedding,nn.Linear)):
                nn.init.normal_(layer.weight,std=0.02)
    def forward(self,x):
        z=self.emb(x)+self.pos(torch.arange(x.shape[1],device=x.device))
        return F.linear(self.norm(self.blocks(z)),self.emb.weight)

def encode(s,vocab):
    lookup={v:i for i,v in enumerate(vocab)}
    return [lookup.get(c,3) for c in s]

@torch.inference_mode()
def sample(model, vocab, active, title, seed, temperature=0.78, top_k=24):
    model.eval()
    dev=next(model.parameters()).device
    gen=torch.Generator(device=dev).manual_seed(seed)
    prefix=encode("【"+title+"】\n",vocab)
    seq=[1]+prefix
    output=[]
    for j in range(min(90,T-len(seq))):
        logits=model(torch.tensor([seq],device=dev))[0,-1].float()
        logits[:2]=-torch.inf
        logits[3]=-torch.inf
        logits[active:]=-torch.inf
        val,idx=torch.topk(logits/temperature,top_k)
        token=int(idx[torch.multinomial(val.softmax(-1),1,generator=gen)].item())
        if token==2:
            break
        seq.append(token)
        output.append(vocab[token])
    return "".join(output)

def train(steps,seed,device):
    torch.manual_seed(seed)
    torch.set_float32_matmul_precision("high")
    poems=[json.loads(x) for x in (ROOT/"data/poems.jsonl").read_text(encoding="utf-8").splitlines()]
    vocab=SPECIAL+sorted(set("".join(r["text"] for r in poems)))
    active=len(vocab)
    if active>V: raise ValueError("too many characters")
    vocab += [f"<reserved{i}>" for i in range(V-active)]
    dev=torch.device(device)
    def dataset(split):
        rows=[[1]+encode(r["text"],vocab)+[2] for r in poems if r["split"]==split]
        n=max(map(len,rows))
        assert n<=T
        return torch.tensor([r+[0]*(n-len(r)) for r in rows],device=dev)
    tr,va=dataset("train"),dataset("validation")
    m=Poet().to(dev)
    params=sum(p.numel() for p in m.parameters() if p.requires_grad)
    assert params==600_000,params
    opt=torch.optim.AdamW(m.parameters(),lr=0.003,weight_decay=0.02)
    def loss(rows):
        return F.cross_entropy(m(rows[:,:-1]).reshape(-1,V),rows[:,1:].reshape(-1),ignore_index=0)
    @torch.no_grad()
    def evaluate():
        m.eval()
        vals=[(float(loss(x)),int((x[:,1:]!=0).sum())) for x in va.split(32)]
        m.train()
        return sum(a*b for a,b in vals)/sum(b for _,b in vals)
    start=time.perf_counter()
    history=[{"step":0,"validation_loss":evaluate()}]
    print("parameters",params,"device",dev,"train",len(tr),"validation",len(va),history[-1],flush=True)
    best=float("inf")
    for i in range(1,steps+1):
        lr=0.003*min(i/40,1)*(0.17+0.83*(1+math.cos(math.pi*i/steps))/2)
        for group in opt.param_groups: group["lr"]=lr
        batch=tr[torch.randint(len(tr),(32,),device=dev)]
        opt.zero_grad(set_to_none=True)
        l=loss(batch); l.backward()
        nn.utils.clip_grad_norm_(m.parameters(),1.0)
        opt.step()
        if i%100==0 or i==steps:
            row={"step":i,"train_batch_loss":float(l.detach()),"validation_loss":evaluate()}
            history.append(row); print(row,flush=True)
            if row["validation_loss"]<best:
                best=row["validation_loss"]
                torch.save(dict(state_dict={k:v.detach().cpu() for k,v in m.state_dict().items()},vocab=vocab,active=active,step=i),ROOT/"poet-600k.pt")
    meta=dict(parameters=params,seed=seed,steps=steps,train_poems=len(tr),validation_poems=len(va),vocab_size=V,observed_tokens=active,pytorch=torch.__version__,cuda=torch.version.cuda,device=torch.cuda.get_device_name(0) if dev.type=="cuda" else platform.processor(),seconds=round(time.perf_counter()-start,2),history=history,best_step=min(history[1:],key=lambda r:r["validation_loss"])["step"])
    (ROOT/"training-report.json").write_text(json.dumps(meta,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("mode",choices=["train","generate"])
    p.add_argument("--device",default="cpu")
    p.add_argument("--seed",type=int,default=133)
    p.add_argument("--steps",type=int,default=850)
    p.add_argument("--title",default="芯片架构")
    p.add_argument("--count",type=int,default=1)
    args=p.parse_args()
    if args.mode=="train":
        train(args.steps,args.seed,args.device)
    else:
        torch.set_num_threads(2)
        obj=torch.load(ROOT/"poet-600k.pt",map_location="cpu",weights_only=True)
        m=Poet().to(args.device)
        m.load_state_dict(obj["state_dict"],strict=True)
        for i in range(args.count):
            print(json.dumps(dict(seed=args.seed+i,title=args.title,text=sample(m,obj["vocab"],obj["active"],args.title,args.seed+i)),ensure_ascii=False))
if __name__=="__main__":
    main()
