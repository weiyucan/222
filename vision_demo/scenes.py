"""Read-only 3D asset catalogue. No algorithm or third-party dependencies."""
import hashlib
import json
import logging
import math
from pathlib import Path
import re
from statistics import median

MODULES = ('three.module.js', 'gaussians.js')
FIELDS = ['x','y','z','nx','ny','nz'] + [
    f'{name}_{i}' for name, count in [('f_dc',3),('f_rest',45),('scale',3),('rot',4)]
    for i in range(count)]
FIELDS.insert(-7, 'opacity')


def digest(path):
    checksum = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def inspect_model(path):
    with path.open('rb') as f:
        lines = []
        while f.tell() < 16384:
            line = f.readline(1024).strip().decode('ascii')
            if not line:
                raise ValueError('PLY 文件头不完整')
            if line == 'end_header':
                break
            lines.append(line)
        else:
            raise ValueError('PLY 文件头超限')
        n = int(next(x.split()[2] for x in lines if x.startswith('element vertex ')))
        props = [x for x in lines if x.startswith('property ')]
        if (lines[:2] != ['ply','format binary_little_endian 1.0'] or n <= 0
                or props != ['property float '+x for x in FIELDS]
                or path.stat().st_size != f.tell()+n*4*len(props)):
            raise ValueError('高斯属性、格式或二进制长度错误')
        return n


def cameras(path):
    cams = sorted(read(path), key=lambda c:c['img_name'])
    if not cams or len(set(c['img_name'] for c in cams)) != len(cams):
        raise ValueError('缺少相机或名称重复')
    for c in cams:
        r, p = c['rotation'], c['position']
        if len(r)!=3 or len(p)!=3 or any(len(row)!=3 for row in r):
            raise ValueError('相机维度错误')
        if not all(math.isfinite(x) for x in p+sum(r,[])) or not all(
                0 < c[k] < math.inf for k in ['fx','fy','width','height']):
            raise ValueError('相机参数错误')
        a,b,z = r
        if any(abs(sum(x*y for x,y in zip(u,v)) - int(i==j)) > .001
               for i,u in enumerate(r) for j,v in enumerate(r)) or sum(
                z[i]*(a[i-2]*b[i-1]-a[i-1]*b[i-2]) for i in range(3)) < .999:
            raise ValueError('旋转矩阵异常')
    pairs = list(zip(cams,cams[1:]))
    steps = [math.dist(a['position'],b['position']) for a,b in pairs]
    angles = [math.acos(min(1,max(-1,(sum(x*y for x,y in zip(sum(a['rotation'],[]),
              sum(b['rotation'],[])))-1)/2))) for a,b in pairs]
    cuts = [i+1 for i,(d,r) in enumerate(zip(steps,angles)) if d>5*median(steps) or r>.65]
    return cams, dict(steps=steps, radians=angles, cuts=cuts)


def local(root, name):
    p = root/name
    if p.resolve()!=p or not p.is_file():
        raise ValueError('资源缺失或路径重定向')
    return p


def catalogue(root):
    result, files, errors = [], {}, []
    root = root.absolute()
    try:
        vendor = root/'vendor'
        versions = read(local(vendor,'versions.json'))
        for name in MODULES:
            path = local(vendor,name)
            if digest(path)!=versions['hashes'][name]:
                raise ValueError('渲染依赖不完整')
            files['/demo/vendor/'+name] = path
    except Exception:
        logging.exception('3D dependencies unavailable')
        return [], {}, ['未安装三维资源或本地渲染依赖不完整']
    for folder in sorted((root/'scenes').glob('*')):
        sid = folder.name
        if not folder.is_dir() or not re.fullmatch('[a-z0-9_-]{1,48}',sid):
            continue
        try:
            config = read(local(folder,'scene.json'))
            prefix = '/demo/models/'+sid+'/'
            model = local(folder,'point_cloud.ply')
            cam = local(folder,'cameras.json')
            n = inspect_model(model)
            refs, track = cameras(cam)
            hashes = {p.name:digest(p) for p in (model,cam)}
            if hashes!=config['hashes']:
                raise ValueError('相机或模型摘要不匹配')
            if not re.fullmatch(r'[\w .·()-]{1,55}',config['title']) or not isinstance(config['iteration'],int):
                raise ValueError('配置错误')
            presets = config['presets']
            if not presets or not all(type(i) is int and 0<=i<len(refs) for i in presets):
                raise ValueError('无效参考视角')
            previews = {}
            for i in presets:
                name = f'ref-{i}.jpg'
                if (folder/name).is_file():
                    files[prefix+name] = local(folder,name)
                    previews[i] = prefix+name
            tour = config.get('tour',[])
            if not all(i in range(len(refs)) for i in tour) or any(
                    abs(i-j)!=1 or max(i,j) in track['cuts'] for i,j in zip(tour,tour[1:])):
                tour = []
            assets = {p.stem:prefix+hashes[p.name]+'/'+p.name for p in (model,cam)}
            for p in (model,cam):
                files[assets[p.stem]] = p
            cover = previews.get(presets[0])
            if (folder/'cover.jpg').is_file():
                cover = prefix+'cover.jpg'
                files[cover] = local(folder,'cover.jpg')
            result.append(dict(id=sid,title=config['title'],projection='gaussian',source_type='预训练模型',
                category='三维重建',status='validated',count=n,views=len(refs),iteration=config['iteration'],
                size=model.stat().st_size,metric_scale=False,assets=assets,thumbnail_path=cover,
                presets=presets,previews=previews,tour=tour,version=hashes[model.name],
                capabilities=dict(camera_presets=len(presets)>1,measurement=False)))
        except Exception:
            logging.exception('Invalid 3D scene %s',sid)
            errors.append(sid+' 的模型、相机或场景配置校验失败')
    return result, files, errors
