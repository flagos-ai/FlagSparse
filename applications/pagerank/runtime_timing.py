"""Inclusive checkpoint timers plus opt-in synchronized phase diagnostics."""
from .adaptive import measure_ms


class TimedChecker:
    def __init__(self, checker, device, *, measure=True):
        self.measure = measure
        self.checker,self.device=checker,device
        self.ms=0.0
        self.calls=0

    def _call(self,name,*args,**kwargs):
        if not self.measure:
            self.calls += 1
            return getattr(self.checker, name)(*args, **kwargs)
        result,ms=measure_ms(lambda:getattr(self.checker,name)(*args,**kwargs),self.device)
        self.ms+=ms
        self.calls+=1
        return result

    def evaluate(self,*args,**kwargs):
        return self._call('evaluate',*args,**kwargs)

    def reference_step(self,*args,**kwargs):
        return self._call('reference_step',*args,**kwargs)

    def evaluate_with_reference(self,*args,**kwargs):
        if callable(getattr(self.checker,'evaluate_with_reference',None)):
            return self._call('evaluate_with_reference',*args,**kwargs)
        return self.evaluate(*args,**kwargs),self.reference_step(*args,**kwargs)
