"""Build all required real-data artifacts and the trained demonstration bundle."""
from pathlib import Path
import subprocess
import sys
import torch

ROOT=Path(__file__).resolve().parents[1]


def run(script,*args):
    subprocess.run([sys.executable,str(ROOT/'scripts'/script),*args],cwd=ROOT,check=True)


def main():
    torch.set_num_threads(2)
    run('download_real_data.py')
    from transformers import AutoTokenizer,AutoModel
    base=ROOT/'output/person5/pretrained'
    if not all((base/name).exists() for name in ('model.safetensors','config.json','tokenizer.json')):
        print('Preparing pretrained ModernBERT-base...',flush=True)
        base.mkdir(parents=True,exist_ok=True)
        AutoTokenizer.from_pretrained('answerdotai/ModernBERT-base').save_pretrained(base)
        model=AutoModel.from_pretrained('answerdotai/ModernBERT-base',attn_implementation='sdpa')
        model.save_pretrained(base);del model
    run('build_real_bias_dataset.py')
    run('prepare_final_demo.py')
    checkpoint=ROOT/'output/final/run/best/joint.pt'
    if not checkpoint.exists():run('train_final_demo.py')
    else:
        # Existing completed runs are reused only when their data match.
        import json
        metadata=json.loads((checkpoint.parent/'integration.json').read_text(encoding='utf-8'))['metadata']
        dataset=json.loads((ROOT/'output/final/data/dataset.json').read_text(encoding='utf-8'))
        if metadata['provenance']['sha256']!=dataset['sha256']:
            raise ValueError('Existing checkpoint data differ. Keep that run and choose a fresh training output directory.')
    run('package_final_demo.py')
    run('write_final_report.py')
    print('BiasFormer is ready. Double-click Launch_BiasFormer.bat.',flush=True)


if __name__=='__main__':main()
