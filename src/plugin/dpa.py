# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""ctypes host for DPA ABI 1. Host owns sequence history and handle lifetime."""
import ctypes as c

S,U,Z,H=c.c_char_p,c.c_uint32,c.c_size_t,c.c_void_p
class Identity(c.Structure):
    _fields_=[('model',S),('tokenizer',S),('ple',S),('fingerprint',c.c_uint64),('vocab',U),('eos',U)]
class Bank(c.Structure):
    _fields_=[('name',S),('sha256',S)]

def checked(x,typ=U):
    if type(x)!=int or typ(x).value!=x:
        raise ValueError('invalid unsigned integer')
    return x

class Plugin:
    def __init__(self,library):
        self.lib=c.CDLL(str(library))
        def bind(name,result,*args):
            fn=getattr(self.lib,'dpa_v1_'+name)
            fn.restype=result
            fn.argtypes=args
            return fn
        if bind('abi',U)()!=1:
            raise RuntimeError('unsupported DPA ABI')
        self.error=bind('error',S)
        self.open=bind('open',H,S,c.POINTER(Identity),c.POINTER(Bank),Z,Z)
        self.close=bind('close',None,H)
        self.domain=bind('domain',S,H)
        self.rows=bind('rows',c.POINTER(c.c_float),H,c.POINTER(Z))
        self.copy_index=(bind('copy_index',c.c_int,H,c.POINTER(U),Z,c.POINTER(Z))
                         if hasattr(self.lib,'dpa_v1_copy_index') else None)
        self.stage=bind('stage',c.c_int,H,U,U,c.POINTER(U),Z,c.POINTER(U),Z,c.POINTER(Z))

    def prepare(self,root,manifest,names,budget=64<<20):
        def encoded(v):
            if '\0' in v:
                raise ValueError('NUL in configuration')
            return v.encode()
        m=manifest
        identity=Identity(*(encoded(m[k+'_sha256']) for k in ('model','tokenizer','ple')),
                          checked(m['fingerprint'],c.c_uint64),checked(m['vocab']),checked(m['eos']))
        selected=(Bank*len(names))(*(Bank(encoded(k),encoded(m['entries'][k])) for k in names))
        h=self.open(encoded(str(root)),identity,selected,len(names),checked(budget,Z))
        if not h:
            raise ValueError(self.error().decode(errors='replace'))
        return Snapshot(self,h,identity.eos,identity.vocab,
                        {k:m[k] for k in ('model_sha256','tokenizer_sha256','ple_sha256','fingerprint','vocab','eos')})

class Snapshot:
    def __init__(self,plugin,h,eos,vocab,identity):
        from types import MappingProxyType
        self.vocab=vocab
        self.identity=MappingProxyType(identity)
        self.plugin,self.h,self.eos=plugin,h,eos
        self.domain=plugin.domain(h).decode()
    def __enter__(self):
        return self
    def __exit__(self,*exc):
        self.close()
    def close(self):
        if self.h:
            self.plugin.close(self.h)
            self.h=None
    def values(self):
        """Owned contiguous bytes of float32 rows, including sentinel row."""
        if not self.h:
            raise ValueError('closed snapshot')
        count=Z()
        ptr=self.plugin.rows(self.h,c.byref(count))
        return c.string_at(ptr,count.value*128*4)
    def index(self):
        """Copy the immutable context-to-row index as native uint32 records."""
        if not self.h:
            raise ValueError('closed snapshot')
        fn=self.plugin.copy_index
        if fn is None:
            raise RuntimeError('DPA graph execution requires a runtime with dpa_v1_copy_index')
        count=Z()
        if fn(self.h,None,0,c.byref(count)) or count.value%19:
            raise ValueError('invalid projection index')
        result=(U*count.value)()
        if fn(self.h,result,len(result),c.byref(count)) or count.value!=len(result):
            raise ValueError('projection index copy failed')
        return result

    def stage(self,tokens,history=None):
        if not self.h:
            raise ValueError('closed snapshot')
        prev,older=(self.eos,self.eos) if history is None else history
        n=len(tokens)
        inp=(U*n)(*map(checked,tokens))
        out=(U*(16*n))()
        hits=Z()
        if self.plugin.stage(self.h,checked(prev),checked(older),inp,n,out,len(out),c.byref(hits)):
            raise ValueError(self.plugin.error().decode())
        tail=(older,prev)+tuple(inp[max(0,n-2):])
        return out,hits.value,(tail[-1],tail[-2])
