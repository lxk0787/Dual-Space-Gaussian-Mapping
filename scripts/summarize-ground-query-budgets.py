#!/usr/bin/env python3
"""Common wall-time success frontier from immutable query records."""
import json
from pathlib import Path
from collections import defaultdict
from gmmapro.navigation.ompl_common import save,sha

REPO=Path(__file__).resolve().parents[1];OUT=REPO/'reports/latest/navigation_ground_complex_20261028'

def main():
    groups=defaultdict(list)
    for source in json.loads((OUT/'sources.json').read_text()):
        path=Path(source['path']);assert sha(path)==source['sha256']
        row=json.loads(path.read_text());groups[row['method']].append(row)
    result={}
    for method,rows in groups.items():
        result[method]=dict(requests=len(rows),max_query_s=max(r['query_s'] for r in rows),
            successes_within_s={str(t):sum(r['success'] and r['query_s']<=t for r in rows) for t in [1,2,5,10,15,60]})
    save(OUT/'query_budget_success.json',dict(methods=result,script_sha256=sha(__file__),
        note='Common realized query-time frontier, no extrapolation of RRT beyond its 15s search budget; independent validation time excluded for all'))
    for method,data in result.items():print(method,data)

if __name__=='__main__':main()
