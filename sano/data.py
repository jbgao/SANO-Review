import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from torch.utils.data import TensorDataset

def coefficient(rng,n,roughness=2.5,contrast=2.0):
    z=gaussian_filter(rng.standard_normal((n,n)),sigma=max(0.5,n/32*roughness),mode='reflect')
    z=(z-z.mean())/(z.std()+1e-8)
    return np.exp(np.clip(np.log(contrast)*z/2,-np.log(contrast),np.log(contrast)))

def solve_darcy(a):
    """Conservative five-point discretization of -div(a grad u)=1, u=0 on boundary."""
    n=a.shape[0]; h=1/(n-1); m=n-2; mat=lil_matrix((m*m,m*m)); rhs=np.ones(m*m)
    def harmonic(x,y): return 2*x*y/(x+y)
    for i in range(1,n-1):
      for j in range(1,n-1):
        k=(i-1)*m+j-1; diag=0.
        for di,dj in [(1,0),(-1,0),(0,1),(0,-1)]:
          ii=i+di; jj=j+dj; w=harmonic(a[i,j],a[ii,jj])/h**2; diag+=w
          if 0<ii<n-1 and 0<jj<n-1: mat[k,(ii-1)*m+jj-1]=-w
        mat[k,k]=diag
    u=np.zeros((n,n),dtype=np.float32); u[1:-1,1:-1]=spsolve(mat.tocsr(),rhs).reshape(m,m)
    return u

def burgers_step(u,nu,dx,dt):
    # Periodic conservative Rusanov flux and centered diffusion.
    ur=np.roll(u,-1); flux=0.25*(u*u+ur*ur)-0.5*np.maximum(abs(u),abs(ur))*(ur-u)
    return u-dt/dx*(flux-np.roll(flux,1))+nu*dt/dx**2*(ur-2*u+np.roll(u,1))

def solve_burgers(u0,nu=0.02,t_final=0.25):
    u=u0.copy(); dx=1/len(u); dt=min(0.35*dx/(max(1.0,np.max(abs(u)))),0.35*dx*dx/nu)
    steps=int(np.ceil(t_final/dt)); dt=t_final/steps
    for _ in range(steps): u=burgers_step(u,nu,dx,dt)
    return u.astype(np.float32)

def solve_reaction(u0,dt=0.002,t_final=0.1,diffusivity=0.01):
    # Periodic reaction-diffusion: u_t = D Laplacian u + u - u^3.
    u=u0.copy(); n=u.shape[0]; k=2*np.pi*np.fft.fftfreq(n,d=1/n)
    kk=k[:,None]**2+k[None,:]**2; steps=int(np.ceil(t_final/dt)); dt=t_final/steps
    for _ in range(steps):
        u=np.fft.ifft2(np.fft.fft2(u+dt*(u-u**3))/(1+dt*diffusivity*kk)).real
    return u.astype(np.float32)

def make_dataset(problem='darcy',n=33,count=100,seed=0,roughness=2.5,contrast=2.0):
    rng=np.random.default_rng(seed); xx=[]; yy=[]
    for _ in range(count):
        if problem=='darcy':
            x=coefficient(rng,n,roughness,contrast).astype(np.float32); y=solve_darcy(x)
        elif problem=='burgers':
            grid=np.arange(n)/n; x=sum(rng.normal(scale=0.5/k)*np.sin(2*np.pi*k*grid+rng.uniform(0,2*np.pi)) for k in range(1,6)).astype(np.float32)
            y=solve_burgers(x)
        elif problem=='reaction':
            x=gaussian_filter(rng.standard_normal((n,n)),sigma=max(1,n/16)).astype(np.float32)
            x=x/(np.std(x)+1e-8)*0.5; y=solve_reaction(x)
        else: raise ValueError(problem)
        xx.append(x[None]); yy.append(y[None])
    return TensorDataset(torch.from_numpy(np.stack(xx)),torch.from_numpy(np.stack(yy)))
