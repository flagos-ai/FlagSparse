"""Materialize registered query descriptors without hashing dense arrays online."""
import time


class QueryRuntime:
    def __init__(self,graph,queries,cfg,device):
        import numpy as np
        import torch
        from .ranking_runner import excluded_indices
        from .ranking import RankingProtocol
        self.queries,self.cfg,self.device = queries,cfg,torch.device(device)
        self.shape = queries.V64.shape
        self.excluded = excluded_indices(graph,queries,RankingProtocol(**cfg['ranking']))
        self.initial = torch.empty(self.shape,dtype=torch.float64,device=device)
        self.v = torch.empty_like(self.initial)
        # This mapping and registered descriptor validation belong to graph/setup.
        self.seed_indices = None
        if queries.seed_nodes:
            ids = graph.node_ids if graph.node_ids is not None else np.arange(graph.n)
            mapping = {int(v):i for i,v in enumerate(ids)}
            self.seed_indices = [[mapping[int(v)] for v in (s if isinstance(s,(list,tuple)) else [s])]
                                 for s in queries.seed_nodes]
        self.n = graph.n

    def materialize(self, *, measure=True):
        import torch
        from .adaptive import synchronize
        if measure:
            synchronize(self.device)
            start=time.perf_counter()
        kind=self.cfg['personalization']['kind']
        if self.seed_indices is not None:
            self.v.zero_()
            rr,cc,weights=[],[],[]
            for col,indices in enumerate(self.seed_indices):
                rr.extend(indices); cc.extend([col]*len(indices)); weights.extend([1./len(indices)]*len(indices))
            ri=torch.tensor(rr,device=self.device,dtype=torch.long)
            w=torch.tensor(weights,device=self.device,dtype=torch.float64)
            if self.v.ndim==1:
                self.v[ri]=w
            else:
                self.v[ri,torch.tensor(cc,device=self.device,dtype=torch.long)]=w
        elif kind=='uniform' or (kind=='auto' and self.cfg['task']=='pr'):
            self.v.fill_(1./self.n)
        else:
            # Arbitrary dense personalization is a real request payload: upload
            # it each time; never claim an O(B) seed interface for dense input.
            self.v.copy_(torch.tensor(self.queries.V64,device=self.device,dtype=torch.float64))
        init=self.cfg['initialization']['kind']
        if init=='personalization':
            self.initial.copy_(self.v)
        elif init=='uniform':
            self.initial.fill_(1./self.n)
        else:
            self.initial.copy_(torch.tensor(self.queries.initial64,device=self.device,dtype=torch.float64))
        if not measure:
            return self.initial, self.v, None
        synchronize(self.device)
        return self.initial,self.v,(time.perf_counter()-start)*1000
