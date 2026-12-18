"""Offline installer. Only accept directory exports and pinned npm package trees."""
import argparse
import json
from pathlib import Path
import shutil
from scenes import read, digest, cameras, inspect_model, catalogue, MODULES

def write(path,data):
    path.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')

def install(root,packages,source):
    folder = root/'scenes/room2'
    model = source/'gaussians/point_cloud/iteration_7000/point_cloud.ply'
    cam = source/'gaussians/cameras.json'
    if (digest(model)!='a12bf040e5daef1a0246e59056c47fbe72cfc88cc99f1a9e2517183489bda2e9'
            or digest(cam)!='207dc9fbd0f078ea6e5a4b803f994a5bbb86f3a92f2f0592a531edd19778cc11'):
        raise ValueError('Room 2 与指定提交不符')
    inspect_model(model)
    cameras(cam)
    if folder.exists():
        raise FileExistsError('请使用新的安装目录，保留现有场景')
    vendor = root/'vendor'
    vendor.mkdir(exist_ok=False,parents=True)
    versions = {'hashes':{}}
    for name,ver,src,dest in [('three','0.160.0','three.module.js',MODULES[0]),
            ('@mkkellogg/gaussian-splats-3d','0.4.7','gaussian-splats-3d.module.js',MODULES[1])]:
        pkg = name.split('/')[-1]+'-'+ver
        local = packages/pkg/'package'
        meta = read(local/'package.json')
        if (meta['name'],meta['version'])!=(name,ver):
            raise ValueError(pkg)
        versions[name]=ver
        shutil.copy2(local/'LICENSE',vendor/(pkg+'-LICENSE.txt'))
        content=(local/'build'/src).read_bytes()
        if dest==MODULES[1]:
            content=content.replace(b"from 'three'",b"from './three.module.js'")
        (vendor/dest).write_bytes(content)
        versions['hashes'][dest]=digest(vendor/dest)
    write(vendor/'versions.json',versions)
    folder.mkdir(parents=True)
    for p in [model,cam]:
        shutil.copy2(p,folder/p.name)
    write(folder/'scene.json',dict(schema_version='1.0',title='Room 2',iteration=7000,
          revision='15ea1f577726920663cca3b98ca574f3ae7d710e',hashes={p.name:digest(p) for p in [cam,model]},
          presets=[37,36,39,40,35],tour=[36,37,38,39,40,39,38,37,36]))
    scenes,_,errors=catalogue(root)
    if not scenes: raise ValueError(errors)
    print(scenes)

if __name__=='__main__':
    cli=argparse.ArgumentParser()
    cli.add_argument('source',type=Path)
    cli.add_argument('packages',type=Path)
    cli.add_argument('--dest',type=Path,default=Path(__file__).resolve().parents[1]/'outputs/visionspace_3d')
    args=cli.parse_args()
    install(args.dest,args.packages,args.source)
