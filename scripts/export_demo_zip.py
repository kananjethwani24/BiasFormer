"""Export source and the verified trained model for copying to a demonstration computer."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import zipfile
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from biasformer.joint_training import sha256,save_json


def export(destination):
    destination=Path(destination);destination.parent.mkdir(parents=True,exist_ok=True)
    bundle=ROOT/'output/final/demo'
    manifest=json.loads((bundle/'demo.json').read_text(encoding='utf-8'))
    if sha256(bundle/'model/joint.pt')!=manifest['checkpoint_sha256']:
        raise ValueError('The trained checkpoint failed integrity validation')
    files=subprocess.check_output(['git','ls-files','--cached','--others','--exclude-standard'],cwd=ROOT,text=True).splitlines()
    include={p for p in files if (ROOT/p).is_file()}
    include.update(str(p.relative_to(ROOT)).replace('\\','/') for p in bundle.rglob('*')
                   if p.is_file() and p.name!='feedback_features.pt')
    # STORE avoids recompressing a large weight archive on the demonstration CPU.
    with zipfile.ZipFile(destination,'w',compression=zipfile.ZIP_STORED,allowZip64=True) as archive:
        for name in sorted(include):archive.write(ROOT/name,arcname=f'BiasFormer/{name}')
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    info=dict(archive=destination.name,bytes=destination.stat().st_size,sha256=sha256(destination),
              source_commit=revision,checkpoint_sha256=manifest['checkpoint_sha256'],
              note='Includes source and trained model. Python dependencies must be installed on a new computer; raw corpus is not required for demonstration.')
    save_json(destination.with_suffix('.manifest.json'),info)
    print(json.dumps(info,indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',default=str(ROOT/'output/final/BiasFormer_Demo.zip'))
    export(parser.parse_args().out)
