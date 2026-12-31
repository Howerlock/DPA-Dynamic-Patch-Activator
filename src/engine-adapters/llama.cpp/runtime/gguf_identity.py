# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Single-file GGUF v3 identity. Pure Python, no engine or network dependency."""
import hashlib
import json
import mmap
import stat
import sys
import tempfile
import os
import struct
from pathlib import Path


def require(cond, message):
    if not cond:
        raise ValueError(message)


def metadata(path, *, projection_offsets=None):
    with open(path, 'rb') as f, mmap.mmap(f.fileno(),0,access=mmap.ACCESS_READ) as m:
        def take(n):
            require(0<=n<=128<<20 and m.tell()+n<=len(m), 'malformed GGUF field')
            return m.read(n)

        def scalar(fmt):
            return struct.unpack('<'+fmt, take(struct.calcsize('<'+fmt)))[0]

        def string():
            return take(scalar('Q'))

        def field(t, want):
            if t==8:
                return string()
            if t==9:
                kind,n=scalar('I'),scalar('Q')
                require(n<=20000000 and kind!=9, 'unbounded GGUF array')
                if want:
                    require(n<=4096, 'oversized PLE metadata')
                    return [field(kind,False) for _ in range(n)]
                if kind==8:
                    for _ in range(n):
                        length=scalar('Q')
                        require(length<=128<<20 and length<=len(m)-m.tell(),'invalid string')
                        m.seek(length,os.SEEK_CUR)
                else:
                    require(kind in formats,'unsupported array')
                    take(n*struct.calcsize('<'+formats[kind]))
                return n
            require(t in formats,'unsupported GGUF type')
            return scalar(formats[t])

        formats={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
        require(take(4)==b'GGUF' and scalar('I')==3,'requires GGUF v3')
        nt,nk=scalar('Q'),scalar('Q')
        require(0<nt<1000000 and 0<nk<100000,'invalid GGUF counts')
        data={}
        tokenizer=hashlib.sha256()
        for _ in range(nk):
            offset=m.tell()
            key=string().decode()
            require(key not in data,'duplicate metadata')
            data[key]=field(scalar('I'),'.ple.' in key)
            if key.startswith('tokenizer.'):
                tokenizer.update(m[offset:m.tell()])
        require(data['general.architecture']==b'qwen4exp' and data.get('split.count',1)==1,
                'requires single-file Qwen4Exp GGUF')
        tensors={}
        offsets={}
        for _ in range(nt):
            name=string().decode()
            dim=scalar('I')
            require(1<=dim<=4 and name not in tensors,'invalid tensor header')
            shape=[scalar('Q') for _ in range(dim)]
            while len(shape)>2 and shape[-1]==1:
                shape.pop()
            typ=scalar('I')
            offsets[name]=scalar('Q')
            require(offsets[name]<len(m),'tensor out of bounds')
            tensors[name]=[shape,typ]
        p={k.split('.ple.',1)[1]:v for k,v in data.items() if k.startswith('qwen4exp.ple.')}
        require(p['layers']==[1] and p['ngram_size']==3 and p['heads_per_ngram']==8 and
                data['qwen4exp.embedding_length_per_layer_input']==128 and p['conv_kernel']==4,
                'unsupported Qwen4 PLE geometry')
        shape,kind=tensors['per_layer_token_embd.weight']
        vocab=data['tokenizer.ggml.tokens']
        require(shape[0]==128 and len(shape)==2 and kind==8 and
                tensors['blk.1.ple_key.weight']==[[2048,8192],8] and
                tensors['blk.1.ple_value.weight']==[[2048,2048],8] and
                tensors['token_embd.weight'][0]==[2048,vocab] and
                'per_layer_token_embd.scale' not in tensors, 'requires Q8_0 table and Q8_0 projections')
        if projection_offsets is not None:
            align=data.get('general.alignment',32)
            require(type(align) is int and 0<align<=1<<20 and not align&(align-1),'invalid GGUF alignment')
            start=(m.tell()+align-1)//align*align
            for key,cols in (('key',8192),('value',2048)):
                relative=offsets['blk.1.ple_'+key+'.weight']
                require(relative%align==0 and start+relative+2176*cols<=len(m),'invalid PLE weight offset')
                projection_offsets[key]=start+relative
        require(0<p['eos_token_id']<vocab and len(p['layer_multipliers'])==3 and
                len(p['head_vocab_sizes'])==len(p['head_offsets'])==16 and
                all(0<=o<o+n<=shape[1] for o,n in zip(p['head_offsets'],p['head_vocab_sizes'])),
                'invalid PLE address parameters')
        h=0xcbf29ce484222325
        values=[3,8]
        for k in ('layer_multipliers','head_vocab_sizes','head_offsets'):
            values.extend([len(p[k]),*p[k]])
        for value in [*values,shape[1]]:
            for byte in struct.pack('<Q',value):
                h=((h^byte)*0x100000001b3)&((1<<64)-1)
        return dict(tokenizer_sha256=tokenizer.hexdigest(), vocab=vocab,
                    eos=p['eos_token_id'], fingerprint=h,
                    ple=dict(p,table_shape=shape,table_type=kind))


def describe(path, model_sha):
    d=metadata(path)
    desc=dict(schema='dpa-gguf-ple-v1',model_sha256=model_sha,ple=d.pop('ple'))
    digest=hashlib.sha256(json.dumps(desc,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    return dict(d,model_sha256=model_sha,ple_sha256=digest)


def stat_id(path):
    s=Path(path).stat()
    return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]


def inspect(path, refresh=False):
    """Only trust a local private cache owned by the same user as the CLI."""
    path=Path(path).resolve(strict=True)
    require(path.is_file(), 'expected a regular file')
    before=stat_id(path)
    metadata(path)  # reject unsupported geometry before hashing the checkpoint
    cache=None
    try:
        root=Path(os.environ.get('XDG_CACHE_HOME') or Path.home()/'.cache')/'dpa-gguf-v1'
        if root.is_absolute():
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            st=root.lstat()
            if stat.S_ISDIR(st.st_mode) and not st.st_mode&0o077 and st.st_uid==os.getuid():
                key=hashlib.sha256(os.fsencode(path)+repr(before).encode()).hexdigest()
                cache=root/key
    except OSError:
        pass
    fingerprint=None
    if cache and not refresh:
        try:
            st=cache.lstat()
            if (stat.S_ISREG(st.st_mode) and st.st_size==64 and
                    not st.st_mode&0o077 and st.st_uid==os.getuid()):
                raw=cache.read_bytes()
                if len(raw)==64 and all(c in b'0123456789abcdef' for c in raw):
                    fingerprint=raw.decode()
        except OSError:
            pass
    if fingerprint is None:
        print('DPA: verifying complete GGUF SHA-256...',file=sys.stderr)
        with path.open('rb') as f:
            fingerprint=hashlib.file_digest(f,'sha256').hexdigest()
        require(before==stat_id(path),'GGUF changed during hashing')
        if cache:
            try:
                with tempfile.NamedTemporaryFile(dir=cache.parent,delete=False) as f:
                    f.write(fingerprint.encode())
                os.replace(f.name,cache)
            except OSError:
                pass
    d=describe(path,fingerprint)
    require(before==stat_id(path),'GGUF changed during inspection')
    return d
