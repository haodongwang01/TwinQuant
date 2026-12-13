"""Explicit per-worker, per-stream integer buffers prepared before capture."""
from contextlib import contextmanager
from contextvars import ContextVar
import torch

_active=ContextVar('twinquant_integer_workspace',default=None)
_role=ContextVar('twinquant_integer_workspace_role',default='shared_input')


@contextmanager
def workspace_scope(workspace):
    token=_active.set(workspace)
    try:yield
    finally:_active.reset(token)


class _NullRole:
    def __enter__(self):
        return None
    def __exit__(self, exc_type, exc, tb):
        return False


_NULL_ROLE = _NullRole()


@contextmanager
def _active_operator_role(role):
    token=_role.set(role)
    try:yield
    finally:_role.reset(token)


def operator_role(role):
    if _active.get() is None:
        return _NULL_ROLE
    return _active_operator_role(role)


def describe(value):
    if isinstance(value,torch.Tensor):
        return (str(value.device),str(value.dtype),tuple(value.shape),tuple(value.stride()))
    if isinstance(value,(list,tuple)):
        return tuple(describe(v) for v in value)
    return value


class IntegerWorkspace:
    def __init__(self,limit_bytes=384*1024**2):
        self.limit_bytes=limit_bytes
        self.entries={}
        self.preparations=0
        self.buffered_calls=0
        self.frozen=False
        self.last_use=None

    @property
    def nbytes(self):
        storages={}
        for buffers in self.entries.values():
            for value in buffers:
                storage=value.untyped_storage()
                storages[(str(value.device),storage.data_ptr())]=storage.nbytes()
        return sum(storages.values())

    def _store(self,key,buffers):
        self.entries[key]=buffers
        if self.nbytes>self.limit_bytes:
            del self.entries[key]
            raise RuntimeError('Preallocated integer workspace exceeds worker budget')
        self.preparations+=1

    def _key(self,name,args):
        return (torch.cuda.current_stream().cuda_stream,_role.get(),name,describe(args))

    def contiguous(self,value):
        if value.is_contiguous():return value
        key=self._key('contiguous',(value,))
        if key not in self.entries:
            if self.frozen or torch.cuda.is_current_stream_capturing():
                raise RuntimeError('Unprepared integer input staging')
            self._store(key,[torch.empty(value.shape,device=value.device,dtype=value.dtype)])
        output=self.entries[key][0]
        output.copy_(value)
        return output

    def invoke(self,operators,name,args,kind):
        key=self._key(str(operators)+'.'+name,args)
        prepare=key not in self.entries
        if prepare and (self.frozen or torch.cuda.is_current_stream_capturing()):
            raise RuntimeError('Unprepared integer workspace during capture')
        outputs,buffers=getattr(operators,name+'_buffered')(*args,self.entries.get(key,[]),prepare)
        if prepare:self._store(key,list(buffers))
        self.buffered_calls+=1
        if kind=='tensor':return outputs[0]
        return tuple(outputs)

    def identity(self):
        if hasattr(self,'_identity'):return self._identity
        return tuple(sorted((repr(key),tuple((v.data_ptr(),tuple(v.shape),str(v.dtype)) for v in buffers))
                            for key,buffers in self.entries.items()))

    def freeze(self):
        self._identity=self.identity()
        self.frozen=True

    def wait(self):
        if self.last_use is not None:
            torch.cuda.current_stream().wait_event(self.last_use)

    def record_use(self):
        if self.last_use is None:self.last_use=torch.cuda.Event()
        self.last_use.record(torch.cuda.current_stream())


def contiguous(value):
    workspace=_active.get()
    return value.contiguous() if workspace is None else workspace.contiguous(value)


def invoke(operators,name,args,kind='tuple'):
    workspace=_active.get()
    if workspace is None:return getattr(operators,name)(*args)
    return workspace.invoke(operators,name,args,kind)
