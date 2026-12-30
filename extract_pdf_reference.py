"""Optional audit: extract vector markers/curve vertices from the verified PDF of Figure 3.
Requires PyMuPDF. This is digitization, NOT recovery of training parameters.
"""
import argparse
import hashlib
from pathlib import Path
import csv

PREPARATION_SHA256 = "7bbc0ecc0e95dc29ba2df3103ad96670f21e11da5f61ab8b385e39f745f985b0"
PREPARATION_CALIBRATION = (
    (188.05056762695312,458.49920654296875,19.93255615234375,(33,34,35)),
    (419.8325500488281,472.4206237792969,17.047943115234375,(170,171,172)),
)
PREPARATION_X_SCALE = 22.518630981445312 / 10

ARXIV_SHA256 = "f132c9c8227af57a4d2415c9285040daeae13319b614a1018e26f190c1cc8928"
ARXIV_CALIBRATION = (
    (187.973388671875, 458.33740234375, 19.933059692382812, (33, 34, 35)),
    (419.7563781738281, 472.2591857910156, 17.048370361328125, (170, 171, 172)),
)
ARXIV_X_SCALE = 2.251919651031494
PDF_CALIBRATIONS = {
    PREPARATION_SHA256: (PREPARATION_CALIBRATION, PREPARATION_X_SCALE),
    ARXIV_SHA256: (ARXIV_CALIBRATION, ARXIV_X_SCALE),
}

def write_csv(path, header, rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f)
        w.writerow(header)
        w.writerows(rows)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pdf",type=Path)
    parser.add_argument("output",type=Path)
    args=parser.parse_args()
    digest = hashlib.sha256(args.pdf.read_bytes()).hexdigest()
    if digest not in PDF_CALIBRATIONS:
        raise ValueError("Unsupported PDF checksum; a new axis calibration is required.")
    calibration, x_scale = PDF_CALIBRATIONS[digest]
    import fitz
    args.output.mkdir(parents=True,exist_ok=True)
    with fitz.open(args.pdf) as doc:
        drawings=doc[16].get_drawings()
        for n,(x0,y0,y_scale,indices) in enumerate(calibration):
            def convert(x,y):
                return (x-x0)/x_scale,(y0-y)/y_scale
            points=[]
            for d in drawings:
                rect=d["rect"]
                x=(rect.x0+rect.x1)/2
                y=(rect.y0+rect.y1)/2
                if d["type"]=="f" and len(d["items"])==8 and abs(x-x0)<115 and 380<y<530:
                    b,c=convert(x,y)
                    points.append((b,c,int(d["fill"][0]<.4)))
            points.sort()
            assert len(points)==92 and sum(p[2] for p in points)==30
            write_csv(args.output/f"digitized_h{n}.csv",["b_midpoint","C_k","used_for_fit"],
                      [(f"{b:.7f}",f"{c:.7f}",m) for b,c,m in points])
            curves=[]
            for ell,index in enumerate(indices,1):
                for item in drawings[index]["items"]:
                    for vertex in item[1:]:
                        if hasattr(vertex,"x"):
                            b,c=convert(vertex.x,vertex.y)
                            curves.append((ell,f"{b:.7f}",f"{c:.7f}"))
            write_csv(args.output/f"curve_vertices_h{n}.csv",["ell","b","C_curve"],curves)

if __name__=="__main__":
    main()
