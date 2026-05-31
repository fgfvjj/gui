#!/usr/bin/env python3
import os,sys,json,argparse,traceback,warnings
warnings.filterwarnings('ignore')

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--pdb',required=True)
    ap.add_argument('--resid',type=int,required=True)
    ap.add_argument('--cutoff',type=float,default=5.0)
    ap.add_argument('--outdir',default='analysis_output')
    args=ap.parse_args()

    os.makedirs(args.outdir,exist_ok=True)
    out_path=os.path.join(args.outdir,f'single_res_{args.resid}_interactions.txt')

    try:
        import MDAnalysis as mda
        import numpy as np

        if not os.path.exists(args.pdb):
            raise Exception(f'PDB not found: {args.pdb}')

        u=mda.Universe(args.pdb)
        target=u.select_atoms(f'resid {args.resid}')
        if not len(target):
            raise Exception(f'Residue {args.resid} not found in PDB.')

        protein=u.select_atoms('protein')
        neighbors=protein.select_atoms(f'around {args.cutoff} resid {args.resid}').residues

        results=[]
        for res in neighbors:
            if res.resid==args.resid:continue
            dist=float(np.min(mda.lib.distances.distance_array(target.positions,res.atoms.positions)))
            itype='H-bond / Salt bridge' if dist<3.5 else 'Hydrophobic / vdW' if dist<4.5 else 'Weak contact'
            results.append([str(res.resname),int(res.resid),round(float(dist),2),itype])
        results.sort(key=lambda x:x[2])

        with open(out_path,'w') as f:
            f.write(f'Interactions for residue {args.resid} (cutoff={args.cutoff}A)\n')
            f.write('-'*60+'\n')
            for rn,rid,dist,itp in results:
                f.write(f'{rn:<6} {rid:<6}  dist={dist:5.2f}A  {itp}\n')

        print(json.dumps({
            'resid':args.resid,'cutoff':args.cutoff,
            'out_path':out_path,'interactions':results
        }))

    except Exception as e:
        print(json.dumps({'error':str(e),'traceback':traceback.format_exc()}),file=sys.stderr)
        sys.exit(1)

if __name__=='__main__':main()
