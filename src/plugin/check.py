# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
import ctypes as c,hashlib,json,struct,sys,tempfile
from pathlib import Path
from dpa import Plugin

def tiny(root):
    m={k+'_sha256':'01'*32 for k in ('model','tokenizer','ple')}
    m.update(fingerprint=123,vocab=256,eos=255,entries={})
    for name,v in [('a',1),('b',2),('c',3),('neg_a',-1),('alias',1),('DPA.ru',4)]:
        raw=b'DPANB001'+struct.pack('<I',1)+bytes([1])*96+struct.pack('<QIIIIQ',123,256,255,16,128,1)
        raw+=struct.pack('<4I',3,8,7,6)+struct.pack('<f',v)[2:]*128
        (root/(name+'.dpa')).write_bytes(raw)
        m['entries'][name]=hashlib.sha256(raw).hexdigest()
    return m

def reject(fn):
    try:
        with fn():pass
    except ValueError:return
    raise AssertionError('expected failure')

def check(root,m):
    plugin=Plugin(sys.argv[1])
    def prepare(names):return plugin.prepare(root,m,names)
    reject(lambda:prepare(['a','alias']))
    reject(lambda:plugin.prepare(root,m,['a'],1))
    reject(lambda:plugin.prepare(root,dict(m,model_sha256='ff'*32),['a']))
    reject(lambda:plugin.prepare(root,dict(m,entries={'a':'ff'*32}),['a']))
    with prepare(['a','b','c']) as x,prepare(['c','b','a']) as y,prepare(['b']) as b:
        assert x.domain==y.domain!=b.domain and x.values()==y.values()
    with prepare([]) as base,prepare(['a','neg_a']) as zero:
        assert base.values()==zero.values()==bytes(512)
        assert not len(base.index()) and not len(zero.index())
    raw=(root/'DPA.ru.dpa').read_bytes()
    with prepare(['DPA.ru']) as s:
        values=s.values()
        index=s.index()
        assert len(index)>0 and len(index)%19==0
        assert plugin.copy_index(s.h,index,len(index)-1,c.byref(c.c_size_t()))!=0
        for a0 in range(0,len(index),19):
            token,prev,older=index[a0:a0+3]
            assert index[a0+3:a0+19]==s.stage([token],(prev,older))[0][:]
            if a0:assert index[a0-19:a0-16]<index[a0:a0+3]
        for head,t,p,o,*vec in struct.iter_unpack('<4I128H',raw[140:]):
            ids,hits,_=s.stage([t],(p,o))
            start=ids[head]*512
            assert values[start:start+512]==struct.pack('<128I',*[x<<16 for x in vec])
        seq=[o,p,t,m['eos'],t]
        full,hits,end=s.stage(seq)
        assert hits>0
        left,lh,state=s.stage(seq[:2])
        right,rh,tail=s.stage(seq[2:],state)
        assert bytes(left)+bytes(right)==bytes(full) and lh+rh==hits and end==tail
        assert full[-16:]==s.stage([t])[0][:]
        reject(lambda:s.stage([m['vocab']]))
        with prepare(['b']) as b:
            assert b.domain!=s.domain and s.stage(seq)[0][:]==full[:]
    reject(lambda:s.stage(seq))
    print('PASS: ABI, identities, budgets, composition, EOS, chunks, isolation, exact row vectors:',(len(raw)-140)//272)

if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required')
    if len(sys.argv)>2:
        fixture=Path(sys.argv[2])
        check(fixture/'banks',json.loads((fixture/'cases.json').read_text())['nbank'])
    else:
        with tempfile.TemporaryDirectory() as t:check(Path(t),tiny(Path(t)))
