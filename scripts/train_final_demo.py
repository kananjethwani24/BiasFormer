"""Train and evaluate the final CPU demonstration checkpoint on real data."""
import argparse
from pathlib import Path
import sys
import torch
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from biasformer.integrate import load_parts
from biasformer.joint_model import JointConfig,build_model
from biasformer.joint_training import sha256
from biasformer.cached_training import train_cached


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',default=str(ROOT/'output/final/data'))
    p.add_argument('--out',default=str(ROOT/'output/final/run'))
    a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(42)
    parts,manifest=load_parts(a.data)
    base=ROOT/'output/person5/pretrained'
    config=JointConfig(model_name=str(base),max_history=2,max_length=1024)
    tokenizer,model=build_model(config)
    model.joint_config.model_name='answerdotai/ModernBERT-base'
    manifest['backbone_sha256']=sha256(base/'model.safetensors')
    train_cached(model,tokenizer,parts,a.out,manifest)


if __name__=='__main__':main()
