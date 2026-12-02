"""Conservative near-duplicate audit before final Baker inference."""
import argparse
import json
import re
from pathlib import Path
import cv2
import numpy as np
from human_alignment.baker_prepare import cropped
from human_alignment.baker import validate_manifest
from human_alignment.clean_recognition import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=Path('outputs/baker/data'))
    args=parser.parse_args()
    root=args.data
    records=json.loads((root/'preparation.json').read_text())['sources']
    sources={r['source_id']:r for r in records}
    paths=sorted((root/'raw/original').glob('*/*.jpg'))
    masks=[]
    for path in paths:
        mask=cropped(path)
        h,w=mask.shape
        scale=120/max(h,w)
        resized=cv2.resize(mask,(round(w*scale),round(h*scale)),interpolation=cv2.INTER_NEAREST)
        h,w=resized.shape
        normalized=np.zeros((128,128),bool)
        normalized[(128-h)//2:(128-h)//2+h,(128-w)//2:(128-w)//2+w]=resized
        masks.append(normalized)
    parent=list(range(len(paths)))
    def find(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i
    links=[]
    for i,a in enumerate(masks):
        for j in range(i):
            b=masks[j]
            score=max(np.count_nonzero(a&c)/np.count_nonzero(a|c) for c in (b,b[:,::-1]))
            if score>=.97:
                links.append(dict(a=paths[i].stem,b=paths[j].stem,iou=float(score)))
                parent[find(i)]=find(j)
    groups={}
    for i,path in enumerate(paths):
        if path.stem in sources:
            groups.setdefault(find(i),[]).append(path.stem)
    excluded=[]
    priority={'reference':0,'pilot':1,'final':2}
    for group in groups.values():
        if len(group)<2:
            continue
        labels={re.sub(r'\d+$','',s) for s in group}
        if len(labels)>1:
            excluded.extend(group)
        else:
            ordered=sorted(group,key=lambda s:(priority[sources[s]['subset']],int(re.search(r'\d+$',s)[0])))
            excluded.extend(ordered[1:])
    counts={}
    for subset in ('pilot','final'):
        path=root/f'manifest_{subset}_audited.json'
        if path.exists():
            raise FileExistsError(path)
        data=json.loads((root/f'manifest_{subset}.json').read_text())
        data['images']=[r for r in data['images'] if r['source_id'] not in excluded]
        data['source_audit']+='; additionally excluded conservative near-duplicate clusters at normalized-mask IoU >=0.97 including horizontal reflection; retained reference before pilot before final, then lowest numeric source ID; see source_audit.json'
        path.write_text(json.dumps(data,indent=2)+'\n')
        validate_manifest(path)
        counts[subset]=dict(images=len(data['images']),
            references=sum(r['split']=='reference' for r in data['images']),
            test_sources=len({r['source_id'] for r in data['images'] if r['split']=='test'}))
    report=dict(links=links,excluded=excluded,counts=counts,code_sha256=digest(__file__),
        interpretation='Conservative source-overlap screen, not proof of distinct photographic identities; all exclusions selected before alignment inference')
    (root/'source_audit.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))

if __name__=='__main__':
    main()
