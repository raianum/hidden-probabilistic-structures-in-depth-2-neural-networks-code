"""Check the manuscript's window robustness statement and binning conventions."""
import argparse
from pathlib import Path
from figure3_corrected import fit_curve
from reproduce_figure3 import get_bins,write_csv,DEFAULT_DATA

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir",type=Path,default=DEFAULT_DATA)
    p.add_argument("--output",type=Path,default=Path("output/window_audit.csv"))
    args=p.parse_args()
    rows=[]
    for n in (0,1):
        for a_center in range(9,14):
            b,y,mask,stats=get_bins(args.data_dir,n,a_rep=a_center)
            for ell in (1,2,3):
                rows.append(dict(fit_curve(b[mask],y[mask],n,ell,a_rep=a_center),**stats))
        for binning,fold in (("fixed",False),("historical",True)):
            b,y,mask,stats=get_bins(args.data_dir,n,binning=binning,fold_negative_a=fold)
            for ell in (1,2,3):
                rows.append(dict(fit_curve(b[mask],y[mask],n,ell),**stats))
    args.output.parent.mkdir(parents=True,exist_ok=True)
    write_csv(args.output,rows)
    print(args.output)

if __name__=="__main__":
    main()
