import argparse, random, json, copy
from micga_data import load
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from torch.func import functional_call
from sklearn.metrics import f1_score

# Input: list of conversations, each dict x=[T,A,V] arrays [N,D], y=[N].
def batch(rows, device):
    n=max(len(r['y']) for r in rows); b=len(rows)
    xs=[torch.zeros(b,n,np.asarray(rows[0]['x'][m]).shape[-1],device=device) for m in range(3)]
    y=torch.full((b,n),-100,dtype=torch.long,device=device)
    for i,r in enumerate(rows):
        l=len(r['y']); y[i,:l]=torch.as_tensor(r['y'],device=device)
        for m in range(3): xs[m][i,:l]=torch.as_tensor(r['x'][m],device=device,dtype=torch.float32)
    return xs,y,y.ne(-100)

def corrupt(xs, severity=.5, kind='soft'):
    out=[]
    for x in xs:
        if kind=='soft': z=x+severity*torch.randn_like(x)*x.square().mean(-1,keepdim=True).sqrt().clamp_min(.1)
        elif kind=='hard': z=x*(torch.rand_like(x[...,:1])>=severity)
        elif kind=='all': z=torch.zeros_like(x)
        else: z=x.clone()
        out.append(z)
    return out

def ce(logits,y,mask): return F.cross_entropy(logits[mask],y[mask],reduction='none')
def nll(p,y,mask): return F.nll_loss(p[mask].clamp_min(1e-8).log(),y[mask])

class Branch(nn.Module):
    def __init__(self,d,h,k):
        super().__init__(); self.proj=nn.Linear(d,h); self.context=nn.GRU(h,h,batch_first=True); self.adapter=nn.Linear(h,h); self.head=nn.Linear(h,k)
    def forward(self,x):
        z=self.context(self.proj(x))[0]; z=z+self.adapter(z); return z,self.head(z)

class Model(nn.Module):
    def __init__(self,dims,h,k,prior):
        super().__init__(); self.branches=nn.ModuleList([Branch(d,h,k) for d in dims]); self.quality=nn.ModuleList([nn.Sequential(nn.Linear(d,h),nn.GELU(),nn.Linear(h,1)) for d in dims]); self.rel=nn.ModuleList([nn.Linear(h,1) for _ in dims]); self.fuse=nn.Linear(3*h,k); self.register_buffer('prior',prior); self.register_buffer('gain',torch.zeros(3)); self.use_quality=True; self.fallback=True
    def forward(self,xs):
        z,u=zip(*(b(x) for b,x in zip(self.branches,xs))); q=torch.cat([v(x).sigmoid() for v,x in zip(self.quality,xs)],-1).detach(); q=q if self.use_quality else torch.ones_like(q)
        e=q*torch.cat([2*r(v).tanh() for r,v in zip(self.rel,z)],-1).exp(); c=.1 if self.fallback else 0.; den=(e.sum(-1,keepdim=True)+c).clamp_min(1e-12); w=e/den; w0=c/den
        p=w0*self.prior+(1-w0)*self.fuse(torch.cat([v*w[...,i:i+1] for i,v in enumerate(z)],-1)).softmax(-1); return p,u,q

def groups(rows,size,rng):
    ids=list(range(len(rows))); rng.shuffle(ids)
    for i in range(0,len(ids),size): yield [rows[j] for j in ids[i:i+size]]

def fit_quality(model,rows,device,rng,epochs,folds=3):
    # Cross-fit reference classifiers by conversation; quality targets never use held-out labels at inference.
    ids=list(range(len(rows))); rng.shuffle(ids); targets=[]
    for f in range(folds):
        held=set(ids[f::folds]); tr=[r for i,r in enumerate(rows) if i not in held]; va=[r for i,r in enumerate(rows) if i in held]
        ref=copy.deepcopy(model.branches); opt=torch.optim.Adam(ref.parameters(),lr=.003)
        for _ in range(epochs):
            for rr in groups(tr,8,rng):
                x,y,mask=batch(rr,device); loss=sum(ce(b(v)[1],y,mask).mean() for b,v in zip(ref,x)); opt.zero_grad(); loss.backward(); opt.step()
        ref.eval()
        with torch.no_grad():
            for rr in groups(va,8,rng):
                x,y,mask=batch(rr,device); base=[ce(b(v)[1],y,mask) for b,v in zip(ref,x)]
                for kind,s in [('clean',0),('soft',.3),('soft',1.),('hard',.5),('all',1.)]:
                    c=corrupt(x,s,kind); target=torch.stack([(-(ce(b(v)[1],y,mask)-l).clamp_min(0)).exp() for b,v,l in zip(ref,c,base)],-1); targets.append(([v[mask].cpu() for v in c],target.cpu()))
    opt=torch.optim.Adam(model.quality.parameters(),lr=.003)
    for _ in range(epochs):
        rng.shuffle(targets)
        for x,t in targets:
            q=torch.cat([b(v.to(device)).sigmoid() for b,v in zip(model.quality,x)],-1); loss=F.mse_loss(q,t.to(device)); opt.zero_grad(); loss.backward(); opt.step()
    model.quality.requires_grad_(False)

def controller(model,a,b):
    was=model.training; model.eval(); x,y,mask=a; xb,yb,mb=b
    with torch.no_grad(): base=nll(model(xb)[0],yb,mb)
    gains=[]
    for i,branch in enumerate(model.branches):
        names=['weight','bias']; params=list(branch.adapter.parameters()); loss=ce(branch(x[i])[1],y,mask).mean(); grads=torch.autograd.grad(loss,params); norm=sum(g.square().sum() for g in grads).sqrt(); repl={f'branches.{i}.adapter.{n}':p.detach()-.01*g.detach()/(norm+1e-8) for n,p,g in zip(names,params,grads)}
        with torch.no_grad(): new=nll(functional_call(model,repl,(xb,))[0],yb,mb); gains.append((base-new).clamp_min(0))
    with torch.no_grad(): model.gain.mul_(.9).add_(torch.stack(gains),alpha=.1)
    model.train(was)

def objective(model,x,y,mask,c,adaptive=True):
    p,u,_=model(x); pc,uc,q=model(c); coeff=.2+.5*model.gain/(model.gain+.01) if adaptive else torch.full_like(model.gain,.2)
    return .5*(nll(p,y,mask)+nll(pc,y,mask))+sum(coeff[i]*ce(u[i],y,mask).mean()+.2*(q[...,i][mask]*ce(uc[i],y,mask)).mean() for i in range(3))/3

@torch.no_grad()
def evaluate(model,rows,device,kind='clean',severity=.5):
    model.eval(); ys=[]; ps=[]; losses=[]
    for rr in groups(rows,8,random.Random(0)):
        x,y,m=batch(rr,device); p=model(corrupt(x,severity,kind))[0]; ys.extend(y[m].cpu().tolist()); ps.extend(p[m].argmax(-1).cpu().tolist()); losses.extend(F.nll_loss(p[m].clamp_min(1e-8).log(),y[m],reduction='none').cpu().tolist())
    return dict(acc=float(np.mean(np.array(ys)==ps)),wf1=f1_score(ys,ps,average='weighted',zero_division=0),macro_f1=f1_score(ys,ps,average='macro',labels=list(range(len(model.prior))),zero_division=0),nll=float(np.mean(losses)))

def synthetic():
    rng=np.random.default_rng(5); centers=[rng.normal(size=(4,d)) for d in (12,8,10)]
    def make(n):
        rows=[]
        for _ in range(n):
            y=rng.integers(0,4,size=int(rng.integers(3,8))); rows.append(dict(y=y.tolist(),x=[(c[y]+rng.normal(size=(len(y),c.shape[1]))*.4).tolist() for c in centers]))
        return rows
    return dict(train=make(30),val=make(8),test=make(8),num_classes=4)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--data'); ap.add_argument('--micga-root'); ap.add_argument('--num-classes',type=int,choices=[4,6],default=6); ap.add_argument('--smoke',action='store_true'); ap.add_argument('--epochs',type=int,default=30); ap.add_argument('--quality-epochs',type=int,default=10); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--variant',choices=['full','baseline','quality','learnability','no-fallback'],default='full'); ap.add_argument('--out',default='results.json'); args=ap.parse_args(); torch.manual_seed(args.seed); rng=random.Random(args.seed); np.random.seed(args.seed); torch.set_num_threads(2)
    if not args.smoke and not args.data and not args.micga_root: ap.error('provide --data or --smoke')
    data=synthetic() if args.smoke else (load(args.micga_root,args.num_classes) if args.micga_root else json.load(open(args.data))); tr,va,te=[data[k] for k in ('train','val','test')]; k=data['num_classes']; device='cuda' if torch.cuda.is_available() else 'cpu'; dims=[len(v[0]) for v in tr[0]['x']]; prior=torch.bincount(torch.tensor([y for r in tr for y in r['y']]),minlength=k).float()+1; model=Model(dims,32 if args.smoke else 128,k,prior/prior.sum()).to(device)
    if len(tr)<6: raise ValueError('need at least six training conversations')
    model.use_quality=args.variant not in ('baseline','learnability'); model.fallback=args.variant not in ('baseline','learnability','no-fallback'); 
    if model.use_quality: fit_quality(model,tr,device,random.Random(args.seed+100),args.quality_epochs)
    else: model.quality.requires_grad_(False)
    torch.manual_seed(args.seed+200); opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.003); best=-1; step=0
    for ep in range(args.epochs):
        model.train()
        for rr in groups(tr,8,rng):
            if ep>= (0 if args.smoke else 5) and step%(2 if args.smoke else 100)==0 and args.variant in ('full','learnability','no-fallback'):
                ids=rng.sample(tr,6); controller(model,batch(ids[:3],device),batch(ids[3:],device))
            x,y,m=batch(rr,device); c=corrupt(x,rng.choice([.3,.5,1.]),rng.choice(['soft','hard','soft','hard','all'])); loss=objective(model,x,y,m,c,args.variant in ('full','learnability','no-fallback')); opt.zero_grad(); loss.backward(); assert torch.isfinite(loss); nn.utils.clip_grad_norm_(model.parameters(),5); opt.step(); step+=1
        score=evaluate(model,va,device)['wf1']; print(ep,float(loss.detach()),score,model.gain.tolist());
        if score>best: best=score; state=copy.deepcopy(model.state_dict())
    model.load_state_dict(state); results={}
    for kind in ('clean','soft','hard','all'):
        torch.manual_seed(2027); results[kind]=evaluate(model,te,device,kind)
    print(results); json.dump(results,open(args.out,'w'),indent=2); torch.save(state,args.out+'.pt')
if __name__=='__main__': main()
