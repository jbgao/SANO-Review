import math
import torch
from torch import nn
import torch.nn.functional as F

class SpectralConv2d(nn.Module):
    def __init__(self, width, modes=12):
        super().__init__(); self.modes=modes
        self.weight=nn.Parameter(torch.randn(width,width,modes,modes,2)*0.02)
    def forward(self,x):
        b,c,h,w=x.shape; z=torch.fft.rfft2(x,norm='ortho'); out=torch.zeros_like(z)
        mh=min(self.modes,h//2); mw=min(self.modes,w//2+1)
        weight=torch.view_as_complex(self.weight[:,:,:mh,:mw].contiguous())
        out[:,:,:mh,:mw]=torch.einsum('bixy,ioxy->boxy',z[:,:,:mh,:mw],weight)
        out[:,:,-mh:,:mw]=torch.einsum('bixy,ioxy->boxy',z[:,:,-mh:,:mw],weight)
        return torch.fft.irfft2(out,s=(h,w),norm='ortho')

class SpectralConv1d(nn.Module):
    def __init__(self,width,modes=16):
        super().__init__(); self.modes=modes; self.weight=nn.Parameter(torch.randn(width,width,modes,2)*0.02)
    def forward(self,x):
        b,c,n=x.shape; z=torch.fft.rfft(x,norm='ortho'); m=min(self.modes,z.shape[-1]); out=torch.zeros_like(z)
        out[:,:,:m]=torch.einsum('bim,iom->bom',z[:,:,:m],torch.view_as_complex(self.weight[:,:,:m].contiguous()))
        return torch.fft.irfft(out,n=n,norm='ortho')

def coords(x):
    spatial=x.shape[2:]; grids=torch.meshgrid(*[torch.linspace(0,1,n,device=x.device,dtype=x.dtype) for n in spatial],indexing='ij')
    return torch.stack(grids,dim=0).unsqueeze(0).expand(x.shape[0],-1,*spatial)

class FNO(nn.Module):
    def __init__(self,dim=2,width=32,modes=12,layers=4):
        super().__init__(); self.dim=dim; self.lift=nn.Conv2d(1+dim,width,1) if dim==2 else nn.Conv1d(1+dim,width,1)
        conv=SpectralConv2d if dim==2 else SpectralConv1d
        point=nn.Conv2d if dim==2 else nn.Conv1d
        self.spectral=nn.ModuleList([conv(width,modes) for _ in range(layers)])
        self.local=nn.ModuleList([point(width,width,1) for _ in range(layers)])
        self.head=nn.Sequential(point(width,width,1),nn.GELU(),point(width,1,1))
    def forward(self,x):
        z=self.lift(torch.cat([x,coords(x)],1))
        for i,(spec,loc) in enumerate(zip(self.spectral,self.local)):
            z=spec(z)+loc(z)
            if i<len(self.spectral)-1: z=F.gelu(z)
        return self.head(z)

class SANO(nn.Module):
    """Reference FNO + coefficient-conditioned warped separable correction.
    Warp is boundary-fixed for dim=2 and endpoints-fixed for dim=1.
    The correction uses a shared fixed sine basis, conditioned coefficients, and grid_sample.
    """
    def __init__(self,dim=2,width=32,modes=12,layers=4,rank=12,warp=True,warp_scale=0.2,periodic=False):
        super().__init__(); self.dim=dim; self.rank=rank; self.warp=warp; self.warp_scale=warp_scale; self.periodic=periodic
        self.reference=FNO(dim,width,modes,layers)
        self.encoder=nn.Sequential(nn.AdaptiveAvgPool2d((8,8)) if dim==2 else nn.AdaptiveAvgPool1d(16),nn.Flatten())
        n=64 if dim==2 else 16
        self.condition=nn.Sequential(nn.Linear(n,128),nn.GELU(),nn.Linear(128,rank+dim))
        # Deterministic spatial frequencies, no trainable basis parameters.
        if dim==2:
            k=math.ceil(math.sqrt(rank)); pairs=[(i,j) for i in range(1,k+1) for j in range(1,k+1)][:rank]
            self.register_buffer('frequencies',torch.tensor(pairs,dtype=torch.float32))
        else: self.register_buffer('frequencies',torch.arange(1,rank+1,dtype=torch.float32)[:,None])
    def forward(self,x):
        b=x.shape[0]; g=coords(x); params=self.condition(self.encoder(x)); coeff=params[:,:self.rank]
        shift=torch.tanh(params[:,self.rank:])*self.warp_scale
        envelope=torch.prod(g*(1-g),dim=1,keepdim=True)* (16 if self.dim==2 else 4)
        if not self.warp: shift=shift*0
        warped=g+envelope*shift.view(b,self.dim,*([1]*self.dim))
        # Keep coordinates in the domain; small warp_scale and boundary envelope ensure this.
        warped=warped.clamp(0,1)
        basis=torch.ones((b,self.rank,*x.shape[2:]),device=x.device,dtype=x.dtype)
        for d in range(self.dim):
            freq=self.frequencies[:,d].to(x.dtype).view(1,self.rank,*([1]*self.dim))
            basis=basis*torch.sin(math.pi*freq*warped[:,d:d+1])
        correction=(coeff.view(b,self.rank,*([1]*self.dim))*basis).sum(dim=1,keepdim=True)/math.sqrt(self.rank)
        # Both branches vanish at the boundary by construction.
        boundary=torch.prod(g*(1-g),dim=1,keepdim=True)* (16 if self.dim==2 else 4)
        return (self.reference(x)+correction) if self.periodic else boundary*(self.reference(x)+correction)

class FNOWithBoundary(nn.Module):
    def __init__(self,**kwargs):
        super().__init__(); self.model=FNO(**kwargs)
    def forward(self,x):
        g=coords(x); factor=torch.prod(g*(1-g),dim=1,keepdim=True)*(16 if x.ndim==4 else 4)
        return factor*self.model(x)

def build_model(name,dim=2,width=32,modes=12,layers=4,rank=12,periodic=False):
    if name in ('sano_full', 'sano_full_no_warp'):
        from .full_sano import FullSANO
        return FullSANO(dim=dim, width=width, modes=modes, layers=layers, rank=rank,
                        warp=(name=='sano_full'), periodic=periodic)
    if name=='fno': return FNO(dim,width,modes,layers)
    if name=='fno_bc': return FNOWithBoundary(dim=dim,width=width,modes=modes,layers=layers)
    if name=='sano': return SANO(dim,width,modes,layers,rank,warp=True,periodic=periodic)
    if name=='sano_no_warp': return SANO(dim,width,modes,layers,rank,warp=False,periodic=periodic)
    raise ValueError('Unknown model: '+name)
