#!/usr/bin/env python3
"""Roboflow COCO Segmentation ZIP → v2.3 YOLO Polygon 폴더에 병합 (클래스명 매핑)."""
import argparse, json, shutil, zipfile
from pathlib import Path
from collections import Counter, defaultdict
import yaml

def main():
    p = argparse.ArgumentParser()
    p.add_argument('--zip', type=Path, required=True, help='Roboflow의 COCO Segmentation ZIP')
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--prefix', default='new_')
    p.add_argument('--dry-run', action='store_true')
    a = p.parse_args()
    root = a.root.resolve()
    dst_names = yaml.safe_load((root / 'dataset' / 'data.yaml').read_text(encoding='utf-8'))['names']
    dst_names = {int(k):v for k,v in dst_names.items()} if isinstance(dst_names,dict) else dict(enumerate(dst_names))
    dst_by_name = {name:idx for idx,name in dst_names.items()}
    split_map = {'train':'train','valid':'val','val':'val','test':'test'}
    with zipfile.ZipFile(a.zip) as z:
        names = set(z.namelist())
        plan=[]
        summary=Counter()
        for sf, ds in split_map.items():
            ann_path = f'{sf}/_annotations.coco.json'
            if ann_path not in names: continue
            coco=json.loads(z.read(ann_path))
            cats={c['id']:c['name'] for c in coco['categories']}
            mapping={}
            for catid,name in cats.items():
                if name in dst_by_name: mapping[catid]=dst_by_name[name]
            unknown_used={cats.get(ann['category_id'], str(ann['category_id'])) for ann in coco['annotations'] if ann['category_id'] not in mapping}
            if unknown_used: raise ValueError(f'공식 클래스에 없는 COCO 어노테이션 클래스: {unknown_used}')
            print(f'{sf} -> {ds} COCO 클래스 매핑:', {cats[k]:v for k,v in mapping.items()})
            images={entry['id']:entry for entry in coco['images']}
            lines=defaultdict(list)
            for ann in coco['annotations']:
                cat=ann['category_id']
                if cat not in mapping: continue
                im=images[ann['image_id']]
                segments=ann.get('segmentation')
                if not isinstance(segments,list) or len(segments)!=1 or len(segments[0])<6:
                    raise ValueError(f'단일 Polygon이 아닌 segmentation (RLE/다중 컴포넌트): {sf} ann {ann.get("id")}. 수동 검수/변환 필요')
                pts=segments[0]
                if len(pts)%2: raise ValueError(f'홀수 개 Polygon 좌표: {ann.get("id")}')
                norm=[]
                for i,v in enumerate(pts):
                    denom = im['width'] if i%2==0 else im['height']
                    x = float(v)/denom
                    if not -1e-6 <= x <= 1+1e-6:
                        raise ValueError(f'정규화 범위 초과: ann {ann.get("id")}')
                    norm.append(max(0.0,min(1.0,x)))
                lines[ann['image_id']].append(str(mapping[cat]) + ' ' + ' '.join(f'{v:.7f}' for v in norm))
                summary[dst_names[mapping[cat]]]+=1
            for im in images.values():
                filename=Path(im['file_name']).name
                member=f'{sf}/{filename}'
                if member not in names: raise FileNotFoundError(f'COCO JSON에 있는 이미지가 ZIP에 없음: {member}')
                dest_img=root/'dataset'/'images'/ds/(a.prefix+filename)
                dest_lbl=root/'dataset'/'labels'/ds/(a.prefix+Path(filename).stem+'.txt')
                if dest_img.exists() or dest_lbl.exists(): raise FileExistsError(f'덮어쓰기 방지: {dest_img}')
                plan.append((member,dest_img,dest_lbl,'\n'.join(lines[im['id']])+('\n' if lines[im['id']] else '')))
        if not plan: raise ValueError('Roboflow COCO JSON을 ZIP에서 찾을 수 없음. train/_annotations.coco.json 경로 확인')
        print('Import 이미지:',len(plan),'Polygon 개수:',dict(summary))
        if a.dry_run:
            print('DRY RUN: 파일 변경 없음');return
        for member,img,lab,content in plan:
            img.parent.mkdir(parents=True,exist_ok=True)
            lab.parent.mkdir(parents=True,exist_ok=True)
            with z.open(member) as src, img.open('wb') as dst: shutil.copyfileobj(src,dst)
            lab.write_text(content,encoding='utf-8')
        print('완료. 원본 ZIP 미변경. tools/check_dataset.py 실행 및 mask 시각화 필수')

if __name__ == '__main__': main()
