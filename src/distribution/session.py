# SPDX-FileCopyrightText: 2026 SEKAI | EVA Engineering contributors
# SPDX-License-Identifier: MPL-2.0
"""Offline, line-oriented DPA host. The process owns one model and a fixed bank catalog."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import hashlib
import json
import os
import re
import sys
import tempfile

from dpa import Plugin
from gguf_identity import inspect, require, stat_id


def load_catalog(directory, options):
    mapping={}
    entries={}
    left=64<<20
    require(len(options)<=20,'at most twenty --bank NAME=FILE arguments')
    for option in options:
        alias,sep,filename=option.partition('=')
        require(sep and re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}',alias)
                and alias not in mapping,'use a unique --bank NAME=FILE')
        path=Path(filename)
        require(path.is_file() and 140<=path.stat().st_size<=left,'invalid bank or catalog exceeds 64 MiB')
        with path.open('rb') as f:
            raw=f.read(left+1)
        require(140<=len(raw)<=left,'bank size changed')
        left-=len(raw)
        digest=hashlib.sha256(raw).hexdigest()
        require(digest not in entries,'duplicate bank content')
        (directory/(digest+'.dpa')).write_bytes(raw)
        mapping[alias]=digest
        entries[digest]=digest
    return mapping,entries


def parse_request(line, aliases):
    from dpa_hf_cli import read_json
    request=read_json(line)
    require(set(request)<={'prompt','banks','tokens','id'},'unknown request field')
    prompt=request.get('prompt')
    require(type(prompt) is str and prompt.strip() and len(prompt)<=16384,'invalid prompt')
    prompt.encode('utf8')
    task=request.get('id')
    require(type(task) in (int,str,type(None)),'invalid request ID')
    if type(task) is str:
        task.encode('utf8')
    budget=request.get('tokens',32)
    require(type(budget) is int and 1<=budget<=128,'tokens must be in 1..128')
    names=request.get('banks',[])
    require(type(names) is list and all(type(n) is str and n in aliases for n in names)
            and len(set(names))==len(names),'expected unique bank aliases from startup')
    return task,prompt,budget,sorted(aliases[n] for n in names)


@contextmanager
def runner(args,api,root,manifest,checkpoint,stamp):
    if checkpoint is not None:
        from dpa_hf import _Session
        import torch
        torch.set_num_threads(args.threads)
        device='cuda' if os.environ.get('DPA_SELECTED_CUDA') else 'cpu'
        model=checkpoint.load(device)
        def answer(prompt,budget,selection):
            with api.prepare(root,manifest,selection) as snapshot:
                session=_Session(checkpoint,api,model,snapshot,device)
                try:
                    text=session.generate(prompt,max_new_tokens=budget)
                    return dict(completion=text,hits=session.hits,domain=session.domain)
                finally:
                    session._close()
        yield answer
    else:
        from dpa_llama import Runtime,chat,bridge_path
        require(stamp==stat_id(args.model),'GGUF changed')
        lib=bridge_path(Path(os.environ['DPA_LIB']).parent)
        identity={k:v for k,v in manifest.items() if k!='entries'}
        with Runtime(lib,args.model,identity,args.threads,args.context,quiet=True) as model:
            require(stamp==stat_id(args.model),'GGUF changed during load')
            def answer(prompt,budget,selection):
                require(stamp==stat_id(args.model),'GGUF changed during session')
                text=prompt if args.raw else chat(prompt)
                with api.prepare(root,manifest,selection) as snapshot:
                    model.reset(snapshot)
                    try:
                        return model.generate(text,budget)
                    finally:
                        model.clear()
            yield answer


def emit(reply):
    payload=json.dumps(reply,ensure_ascii=False,allow_nan=False)
    sys.stdout.buffer.write(payload.encode('utf8','backslashreplace')+b'\n')
    sys.stdout.buffer.flush()


def main(args):
    parser=argparse.ArgumentParser(prog='dpa '+args[0],description=__doc__)
    parser.add_argument('model',type=Path)
    parser.add_argument('--bank',dest='banks',action='append',default=[],metavar='NAME=FILE')
    parser.add_argument('--max-weight-gib',type=int,default=4,help='HF checkpoint limit')
    parser.add_argument('--rehash',action='store_true',help='rehash GGUF')
    if args[0]=='session':
        parser.add_argument('--threads',type=int,default=8)
        parser.add_argument('--context',type=int,default=2048,help='GGUF context')
        parser.add_argument('--raw',action='store_true',help='GGUF raw completion (HF always raw)')
    opt=parser.parse_args(args[1:])
    opt.model=opt.model.resolve(strict=True)
    require(1<=getattr(opt,'threads',1)<=128,'invalid thread count')
    api=Plugin(os.environ['DPA_LIB'])
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        aliases,entries=load_catalog(root,opt.banks)
        checkpoint=stamp=None
        if opt.model.is_dir():
            from dpa_hf import inspect_checkpoint
            os.environ.update(HF_HUB_OFFLINE='1',HF_HUB_DISABLE_TELEMETRY='1',TOKENIZERS_PARALLELISM='false')
            checkpoint=inspect_checkpoint(opt.model,max_weight_gib=opt.max_weight_gib)
            identity=checkpoint.identity
            engine='transformers'
        else:
            stamp=stat_id(opt.model)
            identity=inspect(opt.model,opt.rehash)
            engine='llama.cpp'
        manifest=dict(identity,entries=entries)
        with api.prepare(root,manifest,sorted(entries)) as all_banks:
            summary=dict(engine=engine,identity=identity,banks=aliases,combined_domain=all_banks.domain)
        if args[0]=='verify':
            emit(dict(catalog_verified=True,**summary))
            return
        with runner(opt,api,root,manifest,checkpoint,stamp) as generate:
            profile=(('cuda' if os.environ.get('DPA_SELECTED_CUDA') else 'cpu')
                     if checkpoint is not None else os.environ.get('DPA_GGUF_PROFILE','cpu'))
            emit(dict(ready=True,profile=profile,**summary))
            while True:
                line=sys.stdin.buffer.readline(65537)
                if not line:
                    break
                task=None
                try:
                    if len(line)>65536:
                        while line and not line.endswith(b'\n'):
                            line=sys.stdin.buffer.readline(65537)
                        raise ValueError('request exceeds 64 KiB')
                    task,prompt,budget,selected=parse_request(line.decode('utf8'),aliases)
                    reply=generate(prompt,budget,selected)
                except (ValueError,UnicodeError,RecursionError) as exc:
                    emit(dict(id=task,error=str(exc)))
                else:
                    emit(dict(id=task,**reply))
