"""Auditable paired initializer replay; original compute time is charged.

Caches both failures and routes. Contract hashes include geometry, task, body,
domain, all initializer sources and budgets. Never shares optimizer output.
"""
import fcntl
import hashlib
import json
from pathlib import Path
import time
import numpy as np


class PairedPoseSeedCache:
    def __init__(self,initializer,root,contract):
        self.initializer=initializer;self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.contract=contract;self.accounting={}

    def create_path(self,start,goal):
        tick=time.perf_counter()
        key=dict(contract=self.contract,start=np.asarray(start).tolist(),goal=np.asarray(goal).tolist())
        digest=hashlib.sha256(json.dumps(key,sort_keys=True).encode()).hexdigest()
        target=self.root/(digest+'.json');hit=False
        with (self.root/(digest+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            if target.exists():
                packet=json.loads(target.read_text());assert packet['key']==key;hit=True
            else:
                before=time.perf_counter();error=None;path=None
                try:path=self.initializer.create_path(start,goal).tolist()
                except (ValueError,TimeoutError) as exc:error=dict(type=type(exc).__name__,message=str(exc))
                packet=dict(key=key,path=path,error=error,compute_s=time.perf_counter()-before,
                            stats=getattr(self.initializer,'stats',{}))
                temp=target.with_suffix('.tmp');temp.write_text(json.dumps(packet));temp.replace(target)
        self.accounting=dict(cache_hit=hit,cache_key=digest,charged_compute_s=packet['compute_s'],
                             actual_call_s=time.perf_counter()-tick)
        if packet['error']:
            cls=TimeoutError if packet['error']['type']=='TimeoutError' else ValueError
            raise cls(packet['error']['message'])
        return np.asarray(packet['path'])
