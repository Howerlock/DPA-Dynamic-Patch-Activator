# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""End-to-end client exercising the extracted kit, with optional CUDA profiles and synthetic banks."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[2]
SRC=ROOT/'src'
sys.path[:0]=[str(x) for x in (SRC/'distribution', SRC/'plugin', SRC/'training/adapters',
                              SRC/'engine-adapters/transformers',SRC/'engine-adapters/llama.cpp/runtime')]
from extended import artifact

def execute(*args, stdin=b'',success=True):
    gpu=GPU if args[0] in ('train','run','session') else []
    p=subprocess.run([str(ROOT/'dpa'),*gpu,*map(str,args)],input=stdin,stdout=subprocess.PIPE,
                     env={**os.environ,'DPA_PYTHON':sys.executable,'CUDA_VISIBLE_DEVICES':'',
                          'HF_HUB_OFFLINE':'1','OMP_NUM_THREADS':'1','TOKENIZERS_PARALLELISM':'false'},
                     timeout=900)
    assert (p.returncode==0)==success,(p.returncode,p.stdout[:200])
    if not success:
        return []
    if args[0]!='session':
        return [json.loads(p.stdout)]
    return [json.loads(x) for x in p.stdout.splitlines()]


def client_check(model, a, b, prompt, expected, gpu, dense):
    from dpa_local import LocalModel
    from concurrent.futures import ThreadPoolExecutor
    def rejected(fn,kind):
        try:
            fn()
        except kind:
            return
        raise AssertionError('client accepted an invalid operation')
    rejected(lambda: LocalModel(model,gpu="0,1"),ValueError)
    one='GPU-aaaaaaaa-0000-0000-0000-000000000001'
    two=one[:-1]+'2'
    for invalid in [(one,), (one,one.upper()), (one,'0'), (one,two,one), [one,two]]:
        rejected(lambda: LocalModel(model,gpu=invalid),ValueError)
    rejected(lambda: LocalModel(model,gpu=(one,two),dense=True),ValueError)
    if model.is_dir():
        rejected(lambda: LocalModel(model,gpu=(one,two)),ValueError)
    rejected(lambda: LocalModel(model,{"../bad":a}),ValueError)
    client=LocalModel(model,{"a":a,"b":b},gpu=gpu,dense=dense,
                      threads=12 if model.is_file() else 1,context=512)
    rejected(lambda: client.generate(prompt),RuntimeError)
    with client as c:
        assert c.info["profile"]==expected and c.info["banks"].keys()=={"a","b"}
        rejected(lambda: c.generate(prompt,banks=["bad"]),ValueError)
        rejected(lambda: c.generate(prompt,banks=["a","a"]),ValueError)
        rejected(lambda: c.generate(prompt,tokens=129),ValueError)
        # Valid client input which must be rejected inside the worker.
        rejected(lambda: c.generate("<|im_start|>" if model.is_file() else "word1 "*600),ValueError)
        with ThreadPoolExecutor(max_workers=2) as pool:
            rows=list(pool.map(lambda names:c.generate(prompt,banks=names,tokens=3),
                               [[],["a"],["b","a"],["a"],[]]))
        assert [r["hits"] for r in rows]==[0,16,0,16,0]
        assert len({r["id"] for r in rows})==5
        assert rows[0]["domain"]==rows[4]["domain"]!=rows[1]["domain"]==rows[3]["domain"]
        assert rows[0]["completion"]==rows[2]["completion"]==rows[4]["completion"]
        assert rows[1]["completion"]==rows[3]["completion"]
        proc=c._child
    assert proc.poll()==0
    rejected(lambda: client.generate(prompt),RuntimeError)
    short=LocalModel(model,gpu=gpu,dense=dense,timeout=1e-8)
    short._args=[sys.executable,"-I","-B","-c","import sys; sys.stdin.buffer.read()"]
    rejected(lambda: short.__enter__(), TimeoutError)
    assert short._child is None
    print(json.dumps(dict(client="PASS",engine=c.info["engine"],profile=expected,
                          threads=2,ordered_replies=True,timeout_reaped=True,restored=True)))


def check(work, model, options):
    if model is None:
        from test_adapter import model_fixture,Qwen4ExpForCausalLM,Qwen4ExpTextConfig
        from tokenizers import Tokenizer,models,pre_tokenizers
        model=work/'mini'
        model_fixture(Qwen4ExpForCausalLM,Qwen4ExpTextConfig).save_pretrained(model)
        tok=Tokenizer(models.WordLevel({f'word{i}':i for i in range(256)},unk_token='word0'))
        tok.pre_tokenizer=pre_tokenizers.Whitespace()
        tok.save(str(model/'tokenizer.json'))
        prompt='word6 word7 word8'
        key=[6,7,8]
        data=work/'sample.jsonl'
        data.write_text(json.dumps(dict(prompt=prompt,answer='word9 word10'))+'\n')
        learned=work/'learned.dpa'
        if options.client:
            from dpa_local import train
            info=train(model,data,learned,gpu=options.gpu_uuid)
        else:
            info,=execute('train',model,'--data',data,'--output',learned)
        assert info['steps']==1 and info['addresses']==32
        run,=execute('run',model,'--bank',learned,'--prompt',prompt,'--max-new-tokens','2')
        assert run['hits']==16
        ident=execute('inspect',model)[0]['identity']
        opts=['--threads','1']
    else:
        # Trigger the final three control tokens of this specific Qwen4 template.
        prompt='Столица Франции? Ответь одним словом.'
        key=[198,248068,248069]
        ident=execute('inspect',model)[0]
        opts=['--threads','12','--context','512']
    a,b,bad=[work/name for name in ('a.dpa','b.dpa','invalid.dpa')]
    a.write_bytes(artifact(ident,key,.125))
    b.write_bytes(artifact(ident,key,-.125))
    bad.write_bytes(artifact(dict(ident,fingerprint=ident['fingerprint']^1),key,.125))
    catalog=['--bank','a='+str(a),'--bank','b='+str(b)]
    verified,=execute('verify',model,*catalog)
    assert verified['catalog_verified']
    execute('verify',model,'--bank','bad='+str(bad),success=False)
    profile=('cpu' if not GPU else 'cuda' if model.is_dir() else 'cuda-pair' if options.gpu_pair
             else 'cuda-dense' if options.dense else 'cuda-ple')
    if options.client:
        choice=tuple(options.gpu_pair) if options.gpu_pair else options.gpu_uuid
        client_check(model,a,b,prompt,profile,choice,options.dense)
        return
    def request(i,banks):
        return json.dumps(dict(id=i,prompt=prompt,banks=banks,tokens=3)).encode()+b'\n'
    lines=b''.join((request(0,[]),request(1,['a']),request(2,['b','a']),
                    request(3,['bad']),request(4,['a','a']),b'{"banks":[],"banks":[]}\n',
                    b'a'*65537+b'\n',b'\xff\n',request(8,['a']),request(9,[])))
    ready,*r=execute('session',model,*catalog,*opts,stdin=lines)
    assert ready['ready'] and ready['banks']==verified['banks'] and len(r)==10
    assert ready['profile']==profile
    if ready['engine']=='llama.cpp':
        assert all(r[i]['profile']==profile for i in (0,1,2,8,9))
    assert all('error' in r[i] for i in (3,4,5,6,7))
    assert [r[i]['hits'] for i in (0,1,2,8,9)]==[0,16,0,16,0],r
    assert r[0]['completion']==r[2]['completion']==r[9]['completion']
    assert r[1]['completion']==r[8]['completion'] and r[1]['domain']==r[8]['domain']
    assert r[0]['domain']==r[9]['domain'] and r[2]['domain']==verified['combined_domain']
    assert len({r[i]['domain'] for i in (0,1,2)})==3
    print(json.dumps(dict(status='PASS',engine=ready['engine'],profile=profile,valid=5,invalid=5,
                          wrong_identity_rejected=True,restored=True,hits=[0,16,0,16,0])))


if __name__=='__main__':
    if not __debug__ or os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise RuntimeError('requires assertions and hidden GPUs')
    parser=argparse.ArgumentParser()
    parser.add_argument('--gguf',type=Path,help='qualified Qwen4 GGUF with known special tokens')
    devices=parser.add_mutually_exclusive_group()
    devices.add_argument('--gpu-pair',nargs=2,help='two full GPU UUIDs for one GGUF model')
    devices.add_argument('--gpu-uuid',help='explicitly opt in to one idle CUDA GPU')
    parser.add_argument('--dense',action='store_true')
    parser.add_argument('--client',action='store_true',help='test the SDK through dpa_local')
    args=parser.parse_args()
    if args.dense and not (args.gguf and args.gpu_uuid):
        parser.error('--dense requires --gguf and --gpu-uuid')
    GPU=['cuda-dense' if args.dense else 'cuda',args.gpu_uuid] if args.gpu_uuid else []
    if args.gpu_pair:
        if not args.gguf:
            parser.error('--gpu-pair requires --gguf')
        GPU=['cuda-pair',','.join(args.gpu_pair)]
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp),args.gguf,args)
