"""Plot the independent NS panels from the eight-step matched-grid calculation."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm


def main():
    import argparse
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    args = parser.parse_args()
    data = args.data
    meta = json.loads((data / 'run_metadata.json').read_text(encoding='utf-8'))
    if meta['nx'] != 32 or meta['steps'] != 8 or not np.isclose(meta['final_time'], np.pi/2):
        parser.error("These panels use the 32 x 32, eight-step benchmark at t = pi/2.")
    dest = data / 'figures'
    dest.mkdir(parents=True,exist_ok=True)
    q=np.loadtxt(data/'QSRT_final.dat')
    ns=np.loadtxt(data/'NS_final.dat')
    n=32
    if q.shape[0] != n*n or ns.shape[0] != n*n:
        raise ValueError("This panel uses the 32 x 32 benchmark grid.")
    # QSRT: x y rho u_ref v_ref omega_fd_ref; NS: x y u_ref v_ref omega_fd_ref.
    wq=q[:,5].reshape(n,n); wn=ns[:,4].reshape(n,n)
    x=q[:n,0]; y=q[::n,1];X,Y=np.meshgrid(x,y)
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','DejaVu Serif'],
        'font.size':12,'axes.linewidth':1.1,'pdf.fonttype':42,'ps.fonttype':42,
        'xtick.direction':'in','ytick.direction':'in','xtick.top':True,'ytick.right':True})

    fig,ax=plt.subplots(figsize=(4.3,3.55),layout='constrained')
    edges=np.linspace(0,2*np.pi,n+1)
    norm=BoundaryNorm(np.linspace(0,1,33),plt.get_cmap('RdBu_r').N,clip=True)
    im=ax.pcolormesh(edges,edges,np.where(Y>=np.pi,wq,wn),shading='flat',cmap='RdBu_r',norm=norm)
    ax.axhline(np.pi,color='white',linestyle='--',linewidth=.9)
    ax.text(.03,.94,'Ideal QOM-LBM',color='white',weight='bold',va='top',transform=ax.transAxes,fontsize=11)
    ax.text(.03,.06,'Pseudo-spectral NS',color='white',weight='bold',transform=ax.transAxes,fontsize=11)
    ax.set(aspect='equal',xlabel='$x$',ylabel='$y$',title=r'$t=1.5708$')
    for axis in (ax.xaxis,ax.yaxis):
        axis.set_ticks([0,np.pi,2*np.pi]);axis.set_ticklabels(['0',r'$\pi$',r'$2\pi$'])
    cb=fig.colorbar(im,ax=ax,pad=.03,fraction=.05,ticks=[0,.2,.4,.6,.8,1]);cb.set_label(r'$\omega$')
    for ext in ('pdf','png'):fig.savefig(dest/f'fig8_ns_reference_field.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)

    fig,ax=plt.subplots(figsize=(5.3,3.55),layout='constrained')
    xp=np.r_[y,2*np.pi]
    ax.plot(xp,np.r_[wq[:,n//2],wq[0,n//2]],color='#2f5da8',lw=2.0,label='Ideal QOM-LBM')
    ax.plot(xp,np.r_[wn[:,n//2],wn[0,n//2]],color='black',ls='--',lw=1.6,label='Pseudo-spectral NS')
    ax.set(xlim=(0,2*np.pi),ylim=(-.1,.6),xlabel='$y$',ylabel=r'$\omega$',title=r'$x=\pi$, $t=1.5708$')
    ax.set_xticks([0,np.pi/2,np.pi,3*np.pi/2,2*np.pi],['0',r'$\pi/2$',r'$\pi$',r'$3\pi/2$',r'$2\pi$'])
    ax.grid(linestyle='--',alpha=.25);ax.legend(fontsize=10,loc='upper right')
    for ext in ('pdf','png'):fig.savefig(dest/f'fig8_ns_reference_profile.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig)
    print('Two vector PDF panels and PNG previews saved to',dest)

if __name__ == "__main__":
    main()
