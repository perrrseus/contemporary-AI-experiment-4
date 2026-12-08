"""Output-contract tests for the proposed bound; original tests remain intact."""
from pathlib import Path
import sys,random,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'code'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
torch.set_num_threads(1)
from torch import nn
import decode
import decode_equivalent_candidate as candidate
SRC=torch.tensor([[2,4,3]]);LENGTH=torch.tensor([3])

class Tree(nn.Module):
    def __init__(self,seed=0,mode='random'):
        super().__init__();self.seed=seed;self.mode=mode;self.calls=0
    def encode(self,src,lengths):return src.shape[1]
    def init_decode_state(self,memory):return ()
    def decode_step(self,token,state,memory):
        t=int(token[0]);assert t!=3
        prefix=state+(() if t==2 else (t,));self.calls+=1
        if self.mode=='tie':weights={1:1.,3:1.} if not prefix else {3:1.}
        elif self.mode=='early':weights={3:99.,4:1.}
        else:
            rng=random.Random(int.from_bytes(hashlib.sha256(repr((self.seed,prefix)).encode()).digest()[:8]))
            weights={i:float(rng.randint(1,5)) for i in range(7)}
            if self.mode=='no_eos':weights.pop(3)
        logits=torch.full((1,7),float('-inf'))
        for i,w in weights.items():logits[0,i]=torch.tensor(w).log()
        attention=torch.zeros(1,memory);attention[0,min(len(prefix),memory-1)]=1
        return logits,prefix,attention

def compare(seed,mode,width,length,alpha):
    a=Tree(seed,mode);b=Tree(seed,mode)
    x=decode.generate(a,SRC,LENGTH,beam_width=width,max_length=length,alpha=alpha,return_attention=True)
    y=candidate.generate(b,SRC,LENGTH,beam_width=width,max_length=length,alpha=alpha,return_attention=True)
    assert (x.tokens,x.ended,x.score,x.log_probability)==(y.tokens,y.ended,y.score,y.log_probability)
    assert len(x.attention)==len(y.attention) and all(torch.equal(p,q) for p,q in zip(x.attention,y.attention))
    return a,b,x

def test_strict_bound_preserves_lexicographic_score_tie():
    a,b,result=compare(0,'tie',3,3,0.)
    assert result.tokens==[1,3]

def test_prunes_only_losing_active_paths_and_never_expands_eos():
    a,b,result=compare(0,'early',3,8,0.)
    assert result.tokens==[3] and b.calls<a.calls

def test_no_eos_fallback_at_length_limit_is_unchanged():
    for width in [1,3,5]:
        a,b,result=compare(17,'no_eos',width,8,.6)
        assert not result.ended and len(result.tokens)==8 and a.calls==b.calls

def test_random_prefix_trees_match_exactly_across_width_length_alpha():
    for seed in range(30):
        for width in [1,3,5]:
            for length in [1,3,8]:
                for alpha in [0.,.6,1.2]:compare(seed,'random',width,length,alpha)
