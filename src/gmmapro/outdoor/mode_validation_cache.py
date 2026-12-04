"""Ephemeral exact cache for unchanged native-parent/local-mode support tests."""
import numpy as np


class ModeSupportValidationCache:
    def __init__(self):
        self.entries={}
        self.tests=0
        self.hits=0

    def invalid_modes(self,components,parent_modes,modes,*,floor,gate):
        current={};invalid=[]
        for component in sorted(components,key=lambda c:int(c['component_id'])):
            cid=int(component['component_id']);ids=parent_modes.get(cid)
            if not ids:continue
            if component.get('is_free',False):raise ValueError('free parent cannot own a semantic mode')
            mean=np.asarray(component['mean'],np.float64)
            covariance=np.asarray(component['covariance'],np.float64)
            signature=(mean.tobytes(),covariance.tobytes(),float(floor),float(gate))
            old=self.entries.get(cid)
            previous=old[1] if old is not None and old[0]==signature else {}
            versions={mid:int(modes[mid].revision) for mid in sorted(ids)}
            pending=[mid for mid,revision in versions.items() if previous.get(mid)!=revision]
            self.hits+=len(versions)-len(pending);self.tests+=len(pending)
            if pending:
                inverse=np.linalg.inv(covariance+np.eye(3)*floor)
                for mid in pending:
                    # Preserve original scalar floating-point reduction and
                    # strict inequality, including threshold-boundary ties.
                    delta=modes[mid].center-mean
                    if float(delta@inverse@delta)>gate:
                        invalid.append(mid)
                        # Cache only a successfully validated revision. This
                        # also remains correct if a diagnostic caller elects
                        # not to apply the returned rollback immediately.
                        versions.pop(mid)
            current[cid]=(signature,versions)
        # Only the current query working set survives. Departed/removed native
        # parents do not accumulate; a returning parent is revalidated.
        self.entries=current
        return invalid

    def logical_bytes(self):
        return sum(16+12*8+16*len(versions) for _,versions in self.entries.values())
