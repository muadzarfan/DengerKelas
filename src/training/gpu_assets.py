"""Reuse official pinned artifacts; acquire train/validation only, preserve all manifests."""
import copy
from concurrent.futures import ThreadPoolExecutor
from src.data.common import ROOT,read_json,write_json,digest
from src.data.acquire import fetch_file
from src.data.extract import extract_speech,extract_noise


def prepare():
    source=read_json(ROOT/'configs/data_sources.json')
    selected={'data/raw/fleurs/train.tsv','data/raw/fleurs/dev.tsv',
              'data/raw/fleurs/train.tar.gz','data/raw/fleurs/dev.tar.gz',
              'data/raw/demand/OOFFICE_16k.zip','data/raw/demand/OHALLWAY_16k.zip'}
    specs=[s for s in source['files'] if s['path'] in selected or s['path'].startswith('data/checkpoints/whisper-tiny-processor/')]
    assert len([s for s in specs if s['path'] in selected])==6
    manifests={p:digest(p) for p in (ROOT/'data/manifests').glob('*') if p.is_file()}
    with ThreadPoolExecutor(max_workers=3) as pool:
        downloads=list(pool.map(fetch_file,specs))
    subset=copy.deepcopy(source)
    subset['fleurs']['split_mapping']={'train':'train','validation':'dev'}
    subset['demand']['roles']={'train':'OOFFICE','validation':'OHALLWAY'}
    speech=extract_speech(subset); noise=extract_noise(subset)
    from .assets import acquire
    acquire()
    assert all(digest(p)==h for p,h in manifests.items() if p.name!='step4_model.json')
    from .integrity import verify_pretrained
    verify_pretrained()
    result={'status':'passed','official_artifacts':len(downloads),'speech':speech,
            'noise_environments':[n['environment'] for n in noise],
            'final_test_audio_downloaded':False,'source_manifests_regenerated':False}
    write_json(ROOT/'results/step5_gpu/assets.json',result)
    print(result,flush=True)


if __name__=='__main__':prepare()
