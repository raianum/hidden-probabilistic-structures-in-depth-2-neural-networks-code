"""Reproduce arXiv:2612.39320v1 Figure 3 from original training parameter arrays."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from figure3 import fit_curve, load_data, plot

TITLE = "hidden-probabilistic-structures-in-depth-2-neural-networks"
ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT.parent / (TITLE + "-data")
REPORTED_XI = {0: (0.131, 0.0830, 0.0656), 1: (0.0672, 0.0501, 0.0417)}
REPORTED_TAU = {0: (7.46, -7.91, 8.31), 1: (8.48, -9.02, 9.50)}
XI_TOL = {0: (0.0005, 0.00005, 0.00005), 1: (0.00005, 0.00005, 0.00005)}
TAU_TOL = .005

# Keep the existing CSV column identifiers for byte-for-byte reproducibility.
REPORTED_XI_COLUMN = "published_xi"
REPORTED_TAU_COLUMN = "published_tau"
REPORTED_ROUNDING_COLUMN = "matches_published_rounding"

def reference_bins(data_root, n, reference_dir=None):
    """Optional digitized PDF reference, used only for verification."""
    reference_dir = data_root/"reference" if reference_dir is None else Path(reference_dir)
    d = np.loadtxt(reference_dir/f"digitized_h{n}.csv",delimiter=",",skiprows=1)
    if d.ndim != 2 or d.shape[1] != 3 or not np.isfinite(d).all():
        raise ValueError("Invalid reference table")
    b,y,fit = d.T
    if not np.all(np.diff(b)>0) or not np.all(np.isin(fit,[0,1])) or sum(fit)!=30:
        raise ValueError("Invalid reference bin order or mask")
    return b,y,fit.astype(bool)

def get_bins(data_root,n,**kwargs):
    directory=data_root/"data"/f"h{n}"/"p_200"/"beta_1"
    return load_data(directory,n,**kwargs)

def matches_paper(fit):
    n,ell=fit["n"],fit["ell"]
    return (abs(fit["xi"]-REPORTED_XI[n][ell-1]) <= XI_TOL[n][ell-1] and
            abs(fit["tau"]-REPORTED_TAU[n][ell-1]) <= TAU_TOL)

def write_csv(path,rows):
    keys=list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=DEFAULT_DATA)
    parser.add_argument("--output-dir",type=Path,default=ROOT/"output")
    parser.add_argument("--binning",choices=["historical","fixed"],default="historical",
                        help="Historical uses 100 equal bins over selected b range; fixed uses exact-width bins.")
    parser.add_argument("--order",choices=["0","1","both"],default="both")
    parser.add_argument("--a-center",type=int,choices=range(9,14),default=10)
    parser.add_argument("--fold-negative-a",action="store_true",
                        help="Diagnostic only: apply symmetry folding, not the Figure 3 analysis.")
    parser.add_argument("--independent-rerun", action="store_true",
                        help="Fit independently regenerated data without requiring the preprint rounding.")
    args=parser.parse_args()
    orders=(0,1) if args.order=="both" else (int(args.order),)
    inputs={n:get_bins(args.data_dir,n,binning=args.binning,a_rep=args.a_center,
                       fold_negative_a=args.fold_negative_a) for n in orders}
    output=args.output_dir
    output.mkdir(parents=True,exist_ok=True)
    rows=[]
    original=not args.independent_rerun and args.binning=="historical" and args.a_center==10 and not args.fold_negative_a
    for n,(b,y,mask,stats) in inputs.items():
        fits=[]
        for ell in (1,2,3):
            row=fit_curve(b[mask],y[mask],n,ell,a_rep=args.a_center)
            row.update(stats)
            if original:
                row.update({
                    REPORTED_XI_COLUMN: REPORTED_XI[n][ell-1],
                    REPORTED_TAU_COLUMN: REPORTED_TAU[n][ell-1],
                    REPORTED_ROUNDING_COLUMN: matches_paper(row),
                })
            fits.append(row)
        rows.extend(fits)
        plot(output,n,b,y,mask,fits,auto_y=not original)
        write_csv(output/f"bins_h{n}.csv",[
            {"b_midpoint":x,"C_k":v,"used_for_fit":int(m)} for x,v,m in zip(b,y,mask)])
    write_csv(output/"fit_results.csv",rows)
    for row in rows:
        print(f'h{row["n"]} ell={row["ell"]}: xi={row["xi"]:.9g}, tau={row["tau"]:.9g}, '
              f'R2={row["r2"]:.6f}, matches paper={row.get(REPORTED_ROUNDING_COLUMN,"diagnostic")}')
    (output/"run_metadata.json").write_text(json.dumps(
        {"source":"independent_training_parameters" if args.independent_rerun else "original_training_parameters","binning":args.binning,"a_center":args.a_center,
         "fold_negative_a":args.fold_negative_a,"orders":orders,"manuscript":"arXiv:2612.39320v1"},indent=2)+"\n")
    if original and not all(r[REPORTED_ROUNDING_COLUMN] for r in rows):
        raise SystemExit("At least one scale or amplitude differs from the manuscript.")

if __name__=="__main__":
    main()
