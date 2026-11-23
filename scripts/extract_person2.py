"""Deterministically extract reusable definitions, never execute notebook cells."""
import ast
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FUNCTIONS = {"safe_text", "strip_press", "split_instruction", "parse_options",
             "build_rows", "render", "leak_test", "NextChoiceModel"}
VARIABLES = {"ROLE", "SPECIAL", "ROLE_INIT_WORDS", "_EMBEDDED", "_OPT_RX",
             "_RUG_RX", "PARSE_STATS"}


def extract():
    notebook = ROOT / "ModernBERT_Research_Final_Working_ModelB.ipynb"
    definitions = {}
    for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        try:
            tree = ast.parse(source)
        except SyntaxError:  # notebook magics and shell commands
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in FUNCTIONS:
                definitions[node.name] = ast.unparse(node)
            elif isinstance(node, ast.Assign):
                names = [n.id for n in node.targets if isinstance(n, ast.Name)]
                for name in names:
                    if name in VARIABLES:
                        definitions[name] = ast.unparse(node)
    missing = (FUNCTIONS | VARIABLES) - definitions.keys()
    if missing:
        raise ValueError(f"Missing notebook definitions: {missing}")
    header = '''"""Person 2 definitions extracted by scripts/extract_person2.py.

Do not edit by hand; integration overrides belong in joint_data/model.
Importing this module does not execute experiments or download weights.
"""
import re
import collections
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from torch import nn

CFG = {"max_hist": 5}
EXPS = {"peterson": "peterson2021using/exp1.csv",
        "ruggeri": "ruggeri2022globalizability/exp1.csv",
        "wulff_desc": "wulff2018description/exp1.csv"}

'''
    (ROOT / "biasformer/person2.py").write_text(
        header + "\n\n".join(definitions.values()) + "\n", encoding="utf-8")


if __name__ == "__main__":
    extract()
