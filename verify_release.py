"""Verify both Figure 3 panels from original parameter arrays against arXiv:2612.39320v1."""
import argparse
from pathlib import Path
import numpy as np
from figure3 import model,fit_curve
from reproduce_figure3 import reference_bins,get_bins,matches_paper,DEFAULT_DATA

def verify(data_root, reference_dir=None):
    reference_dir = data_root/"reference" if reference_dir is None else Path(reference_dir)
    results=[]
    for n in (0,1):
        b,y,m,stats=get_bins(data_root,n)
        x,c,pdf_mask=reference_bins(data_root,n,reference_dir)
        idx=np.argmin(abs(b[:,None]-x),axis=0)
        xerr=float(np.max(abs(b[idx]-x)))
        yerr=float(np.max(abs(y[idx]-c)))
        if xerr>0.001 or yerr>1e-4 or not np.array_equal(m[idx],pdf_mask):
            raise ValueError(f"h{n}: original panel points not reproduced")
        points=np.loadtxt(reference_dir/f"curve_vertices_h{n}.csv",delimiter=",",skiprows=1)
        curve_errors=[]
        for ell in (1,2,3):
            fit=fit_curve(b[m],y[m],n,ell)
            if not matches_paper(fit):
                raise ValueError(f"h{n} ell={ell}: rounded xi or tau differs")
            curve=points[points[:,0]==ell]
            err=float(np.max(abs(model(curve[:,1],fit["tau"],fit["s"],fit["k"])-curve[:,2])))
            if err>5e-5:
                raise ValueError(f"h{n} ell={ell}: curve differs from PDF")
            curve_errors.append(err)
        results.append(dict(n=n,b_error=xerr,C_error=yerr,curve_error=max(curve_errors),**stats))
    return results

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=DEFAULT_DATA)
    parser.add_argument("--reference-dir", type=Path, help="Use independently extracted PDF reference tables.")
    args=parser.parse_args()
    for r in verify(args.data_dir,args.reference_dir):
        print(f'h{r["n"]}: max errors b={r["b_error"]:.6g}, C={r["C_error"]:.6g}, curve={r["curve_error"]:.6g}; '
              f'MSE={r["mean_final_mse"]:.6g}, bin width={r["bin_width"]:.9g}')
    print("PASS: both panels and all six (xi, tau) pairs match arXiv:2612.39320v1. Full retraining is a separate check.")

if __name__=="__main__":
    main()
