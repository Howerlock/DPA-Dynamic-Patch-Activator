# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Expanded native graph checks. Temporary synthetic files only."""
from contextlib import nullcontext
import ctypes as c
import hashlib
import struct
import sys
import time

from gguf_identity import require


def artifact(identity, triplet, amplitude, heads=range(16)):
    """Build a diagnostic vector with exact BF16 components."""
    header = b'DPANB001'+struct.pack('<I',1)
    header += b''.join(bytes.fromhex(identity[x+'_sha256']) for x in ('model','tokenizer','ple'))
    header += struct.pack('<QIIIIQ',identity['fingerprint'],identity['vocab'],identity['eos'],16,128,len(heads))
    rows = bytearray(header)
    for h in heads:
        rows.extend(struct.pack('<4I',h,*reversed(triplet)))
        for j in range(128):
            raw=struct.pack('<f',amplitude if (j+h)%3 else -amplitude)
            require(raw[:2]==b'\0\0','diagnostic must be exactly representable')
            rows.extend(raw[2:])
    return bytes(rows)


def extended(rt, api, directory, boundary=128):
    """Use full-row SHA-256 fingerprints to bound retained memory."""
    from dpa_llama import chat
    require(8 <= boundary <= 1024 and boundary+4 <= rt.context,'invalid boundary or context')
    stride=rt.vocab*4
    ids=[1000+(i*89)%7600 for i in range(boundary-2)]+[81,82,83,84,85,86]
    parts=[ids[k:min(k+128,boundary)] for k in range(0,boundary,128)]
    parts += [[83],[84,85,86]]
    entries={}
    m=dict(rt.identity,entries=entries)
    def add(name,key,value,heads=range(16)):
        raw=artifact(m,key,value,heads)
        (directory/(name+'.dpa')).write_bytes(raw)
        entries[name]=hashlib.sha256(raw).hexdigest()

    add('left',[81,82,83],.125)
    add('right',[81,82,83],.0625)
    add('sum',[81,82,83],.1875)
    add('undo',[81,82,83],-.125)
    add('miss',[80,82,83],.125)
    add('late',[82,83,84],.125,[15])

    def snapshot(names):
        return api.prepare(directory,m,names)

    report={}
    def run(label,names,expected):
        start=time.monotonic()
        digests=[]
        hits=0
        with (snapshot(names) if names is not None else nullcontext()) as snap:
            rt.reset(snap)
            for part in parts:
                data,count=rt.score(part)
                hits+=count
                require(len(data)==len(part)*stride,'logit length')
                view=memoryview(data)
                for j in range(len(part)):
                    digests.append(hashlib.sha256(view[j*stride:(j+1)*stride]).digest())
                del data,view
            require(hits==expected,'unexpected hits on '+label)
            rt.clear()
            report[label]=dict(hits=hits,seconds=round(time.monotonic()-start,3),
                               aggregate=hashlib.sha256(b''.join(digests)).hexdigest())
        print(label,report[label],file=sys.stderr,flush=True)
        return digests

    baseline=run('plain',None,0)
    require(run('base',[],0)==baseline,'empty differs from unmodified')
    require(run('collision',['miss'],0)==baseline,'wrong older predecessor leaked')
    active=run('composed',['left','right'],16)
    require(active[:boundary]==baseline[:boundary] and active[boundary]!=baseline[boundary],
            'chunk-boundary causality')
    require(run('reversed',['right','left'],16)==active,'selection order matters')
    require(run('oracle',['sum'],16)==active,'split bank differs from exact sum')
    require(run('cancelled',['undo','left'],0)==baseline,'opposite vectors did not cancel')
    late=run('single_head',['late'],1)
    require(late[:boundary+1]==baseline[:boundary+1] and late[boundary+1]!=baseline[boundary+1],
            'single-head prefill causality')
    require(run('restored',[],0)==baseline,'stale context')
    question=chat('Столица Франции? Ответь одним словом.')
    text=question.encode()
    input_ids=(c.c_int32*rt.context)()
    n=rt.encode(rt.handle,text,len(text),input_ids,len(input_ids))
    require(3<=n<=128 and n+8<=rt.context,'chat length')
    with snapshot([]) as empty:
        rt.reset(empty)
        logit,_=rt.score(input_ids[:n])
        scores=memoryview(logit)[-stride:].cast('f')
        token=max(range(rt.vocab),key=scores.__getitem__)
        require(not rt.stop(rt.handle,token),'plain generation stopped at prompt')
        next0,_=rt.score([token])
        rt.reset(empty)
        last,empty_hits=rt.score(input_ids[:n],last=True)
        require(empty_hits==0 and last==logit[-stride:],'last-logit prefill drift')
        rt.clear()
    add('generated',input_ids[n-2:n]+[token],.125)
    with snapshot(['generated']) as selected:
        rt.reset(selected)
        pre,ph=rt.score(input_ids[:n])
        require(ph==0 and pre==logit,'unexpected prompt hit')
        next1,hits=rt.score([token])
        require(hits==16 and next1!=next0,'generated token had no effect')
        rt.reset(selected)
        active_text=rt.generate(question,8)
        require(active_text['hits']>=16,'greedy generation bypassed DPA')
        rt.clear()
    with snapshot([]) as empty:
        rt.reset(empty)
        original=rt.generate(question,8)
        rt.clear()
    return dict(boundary=boundary,rows=len(ids),vocab=rt.vocab,arms=report,
                changed=[i for i,(x,y) in enumerate(zip(baseline,active)) if x!=y],
                first_generated=token,generated_hits=hits,chat_base=original,chat_pulse=active_text,
                result='PASS')
