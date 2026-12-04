#!/usr/bin/env python3
"""Run the frozen scorer unchanged except selecting its primary condition."""
from pathlib import Path
import sys

source = Path(__file__).resolve().parent / 'evaluate-outdoor-full-baseline.py'
code = source.read_text()
replacements = {
    "[.5,1.,2.]": "[.5]",
    "['native','common13']": "['native']",
    ",('common13',COMMON_TAXONOMY,[9,10,11,12,13],lambda x:common_semantic_ids(x,job['dataset']))": "",
}
for old, new in replacements.items():
    if old not in code:
        raise RuntimeError('frozen wrapper target missing: ' + old)
    code = code.replace(old, new)
namespace = {'__name__': '__main__', '__file__': str(source)}
exec(compile(code, str(source), 'exec'), namespace)
