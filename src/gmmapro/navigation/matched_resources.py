"""Observed process-tree resources, not the sum of independent historical peaks."""
import os
import threading
import time
import psutil


class ResourceSampler:
    def __init__(self,pid=None,tree=False,period=.02,full_period=None):
        self.pid=pid or os.getpid();self.tree=tree;self.period=period
        self.full_period=full_period;self.by_pid={}
        self.rss=0;self.uss=0;self.pss=0;self.samples=0;self.full_samples=0;self.errors=0
        self.trace=[];self.started=time.perf_counter();self.stop_event=threading.Event()
        self.thread=threading.Thread(target=self.run,daemon=True)

    def start(self):self.thread.start();return self

    def run(self):
        full_tick=trace_tick=-1.
        while not self.stop_event.is_set():
            try:
                p=psutil.Process(self.pid);procs=[p]+(p.children(recursive=True) if self.tree else [])
                rss=0;uss=pss=0;now=time.perf_counter()-self.started
                full=self.full_period is not None and now-full_tick>=self.full_period
                for process in procs:
                    try:
                        value=process.memory_info().rss;rss+=value
                        entry=self.by_pid.setdefault(str(process.pid),dict(create_time=process.create_time(),rss_peak=0,uss_peak=0,pss_peak=0,full_samples=0))
                        entry['rss_peak']=max(entry['rss_peak'],value)
                        if full:
                            m=process.memory_full_info();uss+=m.uss;pss+=m.pss
                            entry['uss_peak']=max(entry['uss_peak'],m.uss);entry['pss_peak']=max(entry['pss_peak'],m.pss);entry['full_samples']+=1
                    except (psutil.NoSuchProcess,psutil.AccessDenied):self.errors+=1
                self.rss=max(self.rss,rss);self.samples+=1
                if full:
                    self.uss=max(self.uss,uss);self.pss=max(self.pss,pss);full_tick=now;self.full_samples+=1
                if now-trace_tick>=1.:
                    self.trace.append(dict(elapsed_s=now,rss_bytes=rss,uss_bytes=uss if full else None,
                        pss_bytes=pss if full else None,processes=len(procs)))
                    trace_tick=now
            except (psutil.NoSuchProcess,psutil.AccessDenied):self.errors+=1
            self.stop_event.wait(self.period)

    def finish(self):
        self.stop_event.set();self.thread.join()
        return dict(observed_peak_rss_bytes=self.rss,observed_peak_uss_bytes=self.uss,
            observed_peak_pss_bytes=self.pss,rss_samples=self.samples,full_samples=self.full_samples,
            sample_period_s=self.period,full_period_s=self.full_period,process_disappearances_or_permission_errors=self.errors,
            elapsed_s=time.perf_counter()-self.started,trace=self.trace,
            by_pid=self.by_pid,
            scope='simultaneous descendant sum (RSS double-counts shared pages)' if self.tree else 'one isolated planner process')
