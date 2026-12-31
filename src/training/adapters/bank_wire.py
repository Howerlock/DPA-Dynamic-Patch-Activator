# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Portable DPANB001 adapter=1 Python wire subset.
Extracted from frozen nbank-tools/nbank_reference.py SHA256 6dfefdcfc29d8afc8674f2b17fd1a9657b325119230dc1641d93138f0038c02d.
C++ portable Core remains the independent canonical runtime verifier.
"""
from dataclasses import dataclass
import hashlib,re,struct
import numpy as np

MAGIC=b"DPANB001"
# versioned binary little endian: adapter, model/tokenizer/PLE digests,
# address fingerprint, vocab, eos, heads, width, row count (u64).
HEADER=struct.Struct("<8sI32s32s32sQIIIIQ")
KEY=struct.Struct("<IIII")
INDEX=struct.Struct("<IIIIQQ")
INDEX_DTYPE=np.dtype([("head","<u4"),("token","<u4"),("previous","<u4"),("older","<u4"),("bank","<u8"),("row","<u8")])
assert INDEX.size==INDEX_DTYPE.itemsize
ADAPTER=1
NAME=re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*",re.ASCII)
def digest(b):return hashlib.sha256(b).hexdigest()
def valid_name(n):
    if not isinstance(n,str) or len(n)>128 or not NAME.fullmatch(n) or ".." in n:
        raise ValueError("invalid patch name")
    return n

@dataclass(frozen=True)
class Identity:
    model:bytes
    tokenizer:bytes
    ple:bytes
    fingerprint:int
    vocab:int
    eos:int
    heads:int
    width:int
    adapter:int=ADAPTER
    def __post_init__(self):
        if any(type(x)!=bytes or len(x)!=32 for x in (self.model,self.tokenizer,self.ple)):
            raise ValueError("identity digests")
        if self.adapter!=ADAPTER or not 0<=self.fingerprint<2**64 or not 0<self.vocab<2**32-1 or not 0<=self.eos<self.vocab or not 0<self.heads<2**32 or not 0<self.width<2**32:
            raise ValueError("identity geometry")
    def header(self,n):
        return HEADER.pack(MAGIC,self.adapter,self.model,self.tokenizer,self.ple,self.fingerprint,self.vocab,self.eos,self.heads,self.width,n)
    def validate_key(self,k):
        h,t,p,o=k
        if not (0<=h<self.heads and all(0<=v<self.vocab for v in (t,p,o)) and (p!=self.eos or o==self.eos)):
            raise ValueError("noncanonical address")
    @property
    def stride(self):return KEY.size+2*self.width

def encode_bf16(values):
    f=np.asarray(values,dtype="<f4")
    if not np.isfinite(f).all() or np.any(np.abs(f)>16):
        raise ValueError("nonfinite or excessive delta")
    v=f.view("<u4")
    return ((v+np.uint32(0x7fff)+((v>>16)&1))>>16).astype("<u2")
def decode_bf16(b):
    return (np.frombuffer(b,dtype="<u2").astype("<u4")<<16).view("<f4")

def encode(identity, rows):
    """Fixture/export helper; no training or production write."""
    out=[identity.header(len(rows))]
    for k,b in sorted(rows.items()):
        identity.validate_key(k)
        if type(b)!=bytes or len(b)!=2*identity.width:
            raise ValueError("expected BF16 row bytes")
        v=decode_bf16(b)
        if not np.isfinite(v).all() or np.any(np.abs(v)>16):
            raise ValueError("invalid BF16 delta")
        out.extend((KEY.pack(*k),b))
    return b"".join(out)

@dataclass(frozen=True)
class Bank:
    identity:Identity
    content_id:str
    raw:bytes
    rows:int
    def key_at(self,i):return KEY.unpack_from(self.raw,HEADER.size+i*self.identity.stride)
    def lookup(self,k):
        lo,hi=0,self.rows
        while lo<hi:
            mid=(lo+hi)//2
            if self.key_at(mid)<k:lo=mid+1
            else:hi=mid
        if lo==self.rows or self.key_at(lo)!=k:return None
        return self.value_at(lo)
    def value_at(self,i):
        if not 0<=i<self.rows:raise IndexError("bank row")
        pos=HEADER.size+i*self.identity.stride+KEY.size
        return decode_bf16(memoryview(self.raw)[pos:pos+2*self.identity.width])

def parse(raw,identity,expected_digest):
    if type(raw)!=bytes or len(raw)<HEADER.size:raise ValueError("truncated bank")
    if digest(raw)!=expected_digest:raise ValueError("content digest mismatch")
    *_,n=HEADER.unpack_from(raw)
    if raw[:HEADER.size]!=identity.header(n):raise ValueError("incompatible bank identity/version")
    if len(raw)!=HEADER.size+n*identity.stride:raise ValueError("length/count mismatch")
    bank=Bank(identity,expected_digest,raw,n)
    prev=None
    for i in range(n):
        k=bank.key_at(i);identity.validate_key(k)
        if prev is not None and k<=prev:raise ValueError("unsorted or duplicate row")
        pos=HEADER.size+i*identity.stride+KEY.size
        v=decode_bf16(memoryview(raw)[pos:pos+2*identity.width])
        if not np.isfinite(v).all() or np.any(np.abs(v)>16):raise ValueError("invalid BF16 delta")
        prev=k
    return bank
