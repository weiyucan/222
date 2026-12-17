"""Generate a metric vector chessboard for printing at actual size."""
import argparse
from pathlib import Path


def chessboard(cols: int, rows: int, square: float) -> str:
    """Render a white-bordered target. Dimensions refer to internal corners."""
    if cols<3 or rows<3 or square<=0:
        raise ValueError("Need at least 3×3 internal corners and a positive square size")
    w,h=(cols+3)*square,(rows+3)*square
    tiles=[f'<rect x="{(x+1)*square}" y="{(y+1)*square}" width="{square}" height="{square}"/>'
           for y in range(rows+1) for x in range(cols+1) if (x+y)%2==0]
    return (f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}mm" height="{h}mm" viewBox="0 0 {w} {h}">\n'
            f'<rect width="{w}" height="{h}" fill="white"/>\n'+"\n".join(tiles)+
            f'\n<text x="{square}" y="{h-square/3}" font-size="{square/3}">'
            f'{cols} x {rows} inner corners | print 100% | nominal square {square:g} mm</text>\n</svg>\n')


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--board",type=int,nargs=2,required=True)
    parser.add_argument("--square-mm",type=float,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(chessboard(*a.board,a.square_mm),encoding="utf-8")
