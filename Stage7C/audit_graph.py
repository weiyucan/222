"""Offline Stage 7B audit. Reads CSV only, never writes to the input or runs stitching."""
import argparse
import csv
import io
from collections import Counter
from pathlib import Path
from zipfile import ZipFile


def read(root, name):
    if root.is_dir():
        data = (root / name).read_bytes()
    else:
        with ZipFile(root) as z:
            data = z.read(name)
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def components(vertices, edges):
    labels = {v: v for v in vertices}
    for a, b in edges:
        x, y = labels[a], labels[b]
        if x != y:
            labels = {v: x if val == y else val for v, val in labels.items()}
    return labels


def sizes(labels, anonymous):
    return sorted(list(Counter(labels.values()).values())+[1]*anonymous, reverse=True)


def p90(values):
    if not values:
        return ""
    v = sorted(values)
    i = (len(v)-1)*.9
    j = int(i)
    return round(v[j]+(i-j)*(v[min(j+1,len(v)-1)]-v[j]), 6)


def audit(root):
    es = read(root, 'edge_audit.csv')
    ps = read(root, 'pose_pairs.csv')
    groups = read(root, 'edge_summary.csv')
    assert len(es) == sum(int(r['留出边']) for r in groups)
    for row in groups:
        key, n = row['组别'], int(row['注册数'])
        edges = [r for r in es if r['组别'] == key]
        pairs = [r for r in ps if r['group'] == key]
        assert len(edges) == int(row['留出边']), key
        assert not pairs or len(pairs)==n*(n-1)//2, key
        for r in edges:
            expected = ('点数不足' if int(r['双向最小样本数']) < 9 else
                        '超差' if float(r['双向最大超差比例']) > .25 else '通过')
            assert expected == r['定性'], (key,r)
        endpoints = {r[f] for r in edges for f in ('图像A','图像B')}
        vertices = endpoints | {r[f] for r in pairs for f in ('image_id_a','image_id_b')}
        anonymous = n - len(vertices)
        assert anonymous >= 0 and (not pairs or not anonymous), key
        passed = [(r['图像A'],r['图像B']) for r in edges if r['定性']=='通过']
        full = [(r['图像A'],r['图像B']) for r in edges]
        assert len(passed) == int(row['通过']), key
        a = sizes(components(vertices, passed),anonymous)
        all_labels = components(vertices, full)
        b = sizes(all_labels,anonymous)
        assert (len(a),a[0],a.count(1)) == tuple(int(row[f]) for f in ('分量数','最大通过分量帧数','孤立帧')), key
        # Reference poses are used only AFTER the graph has been determined.
        across = [float(r['abs_error_deg']) for r in pairs
                  if all_labels[r['image_id_a']] != all_labels[r['image_id_b']]]
        yield {'组别':key,'注册帧':n,'通过边':len(passed),'全部留出边':len(full),
               '通过图分量数':len(a),'通过图分量大小':' + '.join(map(str,a)),
               '全部留出图分量数':len(b),'全部留出图分量大小':' + '.join(map(str,b)),
               '未出现在任何留出边的帧数':n-len(endpoints),
               '跨全部留出图分量光轴对数':len(across) if pairs else '',
               '跨全部留出图分量光轴夹角误差P90度':p90(across)}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path,help='Stage7B_external.zip or bench directory')
    parser.add_argument('out',type=Path,help='New output CSV file, must not exist')
    args = parser.parse_args()
    rows = list(audit(args.source))
    with args.out.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f'Checked {len(rows)} groups with edge data. Saved {args.out}')
