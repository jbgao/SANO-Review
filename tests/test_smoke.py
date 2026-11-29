import torch
from sano.models import build_model
from sano.data import make_dataset

def test_models():
    for dim in (1,2):
        x=torch.rand((2,1,32) if dim==1 else (2,1,17,17))
        for name in ('fno','sano','sano_no_warp'):
            model=build_model(name,dim=dim,width=8,modes=4,layers=2,rank=4,periodic=dim==1)
            y=model(x); assert y.shape==x.shape and torch.isfinite(y).all()
            y.mean().backward()

def test_data():
    for problem,n in [('darcy',9),('burgers',32),('reaction',16)]:
        ds=make_dataset(problem,n,2,seed=5)
        assert len(ds)==2
        assert torch.isfinite(ds[0][1]).all()
