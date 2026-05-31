#!/usr/bin/env python3
import os,sys,json,argparse,traceback,subprocess,tempfile,warnings
warnings.filterwarnings('ignore',category=DeprecationWarning)
warnings.filterwarnings('ignore',category=UserWarning)

def fix_elements(u):
    import numpy as np
    # Always re-guess: .all() was missing atoms with partial empty elements
    needs_fix=True
    try:
        els=u.atoms.elements
        if hasattr(els,'__len__') and len(els)>0 and not (els=='').any():
            needs_fix=False
    except Exception:
        needs_fix=True

    if not needs_fix:
        return

    # Try MDAnalysis 2.x guessers
    try:
        from MDAnalysis.topology.guessers import guess_atom_element
        guessed=np.array([guess_atom_element(n) for n in u.atoms.names],dtype=object)
        u.add_TopologyAttr('elements',guessed)
        return
    except Exception:pass

    # Try MDAnalysis 2.8+ new guesser API
    try:
        u.guess_TopologyAttrs(to_guess=['elements'])
        return
    except Exception:pass

    # Last resort: strip digits from atom name
    guessed=np.array([n.strip('0123456789')[0].upper() if n.strip('0123456789') else 'X'
                      for n in u.atoms.names],dtype=object)
    u.add_TopologyAttr('elements',guessed)

def fix_bonds(u):
    try:
        if hasattr(u,'bonds') and len(u.bonds)>0:return
    except Exception:pass
    try:u.atoms.guess_bonds();return
    except Exception:pass
    try:
        from MDAnalysis.topology.guessers import guess_bonds
        from MDAnalysis.core.topologyattrs import Bonds
        u.add_TopologyAttr(Bonds(guess_bonds(u.atoms,u.atoms.positions,vdwradii=None)))
    except Exception:pass

def load_universe(tpr,traj):
    import MDAnalysis as mda
    try:
        u=mda.Universe(tpr,traj)
        fix_elements(u)
        fix_bonds(u)
        return u
    except Exception as e:
        if 'tpx version' not in str(e).lower() and 'topology' not in str(e).lower():raise
    tmp=tempfile.mktemp(suffix='.gro')
    for cmd in [['gmx','editconf','-f',tpr,'-o',tmp],['gmx_mpi','editconf','-f',tpr,'-o',tmp]]:
        if subprocess.run(cmd,capture_output=True).returncode==0:break
    else:
        raise RuntimeError('TPR version unsupported and gmx editconf failed.')
    u=mda.Universe(tmp,traj)
    fix_elements(u)
    fix_bonds(u)
    return u

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--tpr',required=True)
    ap.add_argument('--traj',required=True)
    ap.add_argument('--outdir',default='analysis_output')
    ap.add_argument('--lig',default='')
    ap.add_argument('--resid',default='')
    ap.add_argument('--cutoff',type=float,default=0.30)
    ap.add_argument('--step',type=int,default=2)
    ap.add_argument('--radius',type=float,default=20.0)
    args=ap.parse_args()
    os.makedirs(args.outdir,exist_ok=True)
    args.tpr  = os.path.abspath(args.tpr)
    args.traj = os.path.abspath(args.traj)
    os.chdir(args.outdir)

    try:
        import numpy as np
        import pandas as pd
        import prolif as plf
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        u=load_universe(args.tpr,args.traj)
        try:u.atoms.chainIDs=''
        except:pass

        lig_sel=u.select_atoms(f'resid {args.resid}' if args.resid else f'resname {args.lig}')
        if not len(lig_sel):
            raise Exception(f'No ligand atoms found for resid={args.resid} lig={args.lig}')

        # Re-verify elements on the ligand selection specifically
        try:
            if (lig_sel.elements=='').any():
                fix_elements(u)
        except Exception:
            fix_elements(u)

        pro_sel=u.select_atoms(
            f'protein and byres around {args.radius} group ligand',ligand=lig_sel)

        fp=plf.Fingerprint()
        fp.run(u.trajectory[::args.step],lig_sel,pro_sel)

        df=fp.to_dataframe()
        df.columns=pd.MultiIndex.from_tuples(
            [(c[0],c[1].split('.')[0]) for c in df.columns])
        df.to_csv('prolif_fingerprints.csv')

        bc=None
        try:
            fp.plot_barcode()
            plt.savefig('barcode_prolif.png',dpi=300,bbox_inches='tight')
            plt.close()
            bc='barcode_prolif.png'
        except:pass

        occ=df.mean().sort_values(ascending=False)
        print(json.dumps({
            'csv':'prolif_fingerprints.csv','barcode':bc,
            'interactions':[(str(i[0]),str(i[1]),float(v)) for i,v in occ.items() if v>=args.cutoff],
            'frames':len(u.trajectory[::args.step])
        }))

    except Exception as e:
        print(json.dumps({'error':str(e),'traceback':traceback.format_exc()}),file=sys.stderr)
        sys.exit(1)

if __name__=='__main__':main()