"""Предложена ли эта цена? Двунаправленный контекст вокруг каждой возможной суммы."""
from __future__ import annotations
from pathlib import Path
import math
import time
import re
import hashlib

import numpy as np
import core as C
import encoders as E

LENGTH=160

def side_info(r, chat):
    values = E.numeric_context(r)
    for side,turns in [(True,chat[:r.turn]),(True,chat[r.turn+1:]),(False,chat[r.turn+1:])]:
        nums = [C.as_number(m) for msg in turns if msg['side']==side
                for m in C.price_re.finditer(C.clean_text(msg['text']))]
        gaps = [math.log10(x/max(.01,r.value)) for x in nums if x>0]
        closest=min((v-3*round(v/3) for v in gaps),key=abs,default=5)
        values.extend([abs(closest)<.00001,0.00001<closest<.16,-.16<closest<-.00001])
    return values

def context(r,chat):
    # Порядок реплик сохраняется. Метка роли обязательна и для соседней фразы покупателя.
    left=E.compact(r.left)[-160:]
    right=E.compact(r.right)[:160]
    center="Покупатель: "+left+" [MASK] "+E.compact(r.price)+" [MASK] "+right
    before=[]; after=[]
    for j in range(max(0,r.turn-3),min(len(chat),r.turn+4)):
        if j==r.turn:
            continue
        msg=chat[j]
        body=E.compact(msg["text"])
        if not body:
            continue
        prefix="Продавец: " if msg["side"] else "Покупатель: "
        width=115 if abs(j-r.turn)==1 else 68
        if j<r.turn:
            before.append(prefix+body[-width:])
        else:
            after.append(prefix+body[:width])
    return " [SEP] ".join(before),center," [SEP] ".join(after)

def encode(frame,table,tokenizer,device,augment=False):
    import torch
    chats=frame.messages.tolist()
    triples=[]; nums=[]
    for r in table.itertuples(index=False):
        chat=chats[r.row]
        triples.append(context(r,chat))
        nums.append(side_info(r,chat))
    # Не меняем числовые признаки и порядок цен, скрываем идентичность цифр в тексте.
    # Берём всю реплику вместе с соседями, чтобы повторяющиеся суммы остались одинаковыми.
    if augment:
        triples=[tuple(re.sub(r"[1-9]", "9", text) for text in row) for row in triples]
    topics={v:tokenizer.encode(C.names[v],add_special_tokens=False) for v in C.verticals}
    ids=np.full((len(table),LENGTH), tokenizer.pad_token_id,dtype=np.int64)
    lengths=np.empty(len(table),dtype=np.int32)
    focus=np.empty(len(table),dtype=np.int64)
    cls,sep,mark=tokenizer.cls_token_id,tokenizer.sep_token_id,tokenizer.mask_token_id
    for start in range(0,len(table),512):
        seqs=tokenizer([s for parts in triples[start:start+512] for s in parts],
                       add_special_tokens=False,return_attention_mask=False,
                       return_token_type_ids=False,verbose=False)["input_ids"]
        for pos in range(0,len(seqs),3):
            i=start+pos//3
            a,b,c=seqs[pos:pos+3]
            prefix=[cls]+topics[table.category.iat[i]]+[sep]
            k=b.index(mark)
            cap=LENGTH-len(prefix)-3
            if len(b)>cap:
                j=min(max(0,k-cap//2),len(b)-cap)
                b=b[j:j+cap]
            free=cap-len(b)
            ca=min(len(a),free//2)
            cc=min(len(c),free-ca)
            ca=min(len(a),free-cc)
            front=prefix+(a[-ca:] if ca else [])+[sep]
            tokens=front+b+[sep]+c[:cc]+[sep]
            ids[i,:len(tokens)]=tokens
            focus[i]=len(front)+b.index(mark)
            lengths[i]=len(tokens)
    assert np.all(ids[np.arange(len(ids)),focus]==mark)
    return dict(ids=torch.as_tensor(ids,device=device),lengths=lengths,
                num=torch.as_tensor(np.asarray(nums,dtype=np.float32),device=device),
                focus=torch.as_tensor(focus,device=device),pad=tokenizer.pad_token_id)

def fit(train,labels,fit_ids,parts,source,seed,augmented=None,large=False,epochs=4):
    import torch
    from transformers import get_linear_schedule_with_warmup
    dev=train["ids"].device
    rng=np.random.default_rng(seed)
    alt=np.random.default_rng(seed+333)
    d=train["num"].size(1)
    batch=40 if large else 96
    model=E.new_base_network(source,d,dev,seed) if large else E.new_network(d,dev,seed)
    head=list(model.norm.parameters())+list(model.classifier.parameters())
    learnable=[p for p in model.encoder.parameters() if p.requires_grad]
    optimizer=torch.optim.AdamW([
        {"params":learnable,"lr":2.5e-5 if large else 5e-5},
        {"params":head,"lr":3e-4 if large else 6e-4}],weight_decay=.01,fused=True)
    total=math.ceil(len(fit_ids)/batch)*epochs
    schedule=get_linear_schedule_with_warmup(optimizer,max(1,int(.08*total)),total)
    target=torch.as_tensor(labels,device=dev,dtype=torch.float32)
    loss_fn=torch.nn.BCEWithLogitsLoss()
    results={name:[] for name in parts}
    bf=torch.cuda.is_bf16_supported()
    for epoch in range(epochs):
        start=time.monotonic()
        model.train()
        if large:
            model.freeze_dropout()
        running=torch.zeros((),device=dev)
        source_train=train
        if augmented is not None:
            # В каждый проход подменяем только часть обучающих примеров. Размер эпохи тот же.
            change=np.zeros(len(labels),dtype=bool)
            change[fit_ids]=alt.random(len(fit_ids))<.45
            mask=torch.as_tensor(change,device=dev)
            source_train=dict(train)
            source_train["ids"]=torch.where(mask[:,None],augmented["ids"],train["ids"])
            source_train["focus"]=torch.where(mask,augmented["focus"],train["focus"])
            source_train["lengths"]=np.where(change,augmented["lengths"],train["lengths"])
        for rows,width in E.batches(fit_ids,source_train["lengths"],batch,rng):
            idx=torch.as_tensor(rows,device=dev,dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda",dtype=torch.bfloat16,enabled=bf):
                loss=loss_fn(model(source_train,idx,width),target[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            optimizer.step()
            schedule.step()
            running+=loss.detach()*len(rows)
            E.yield_gpu()
        model.eval()
        with torch.inference_mode():
            for name,(data,indices) in parts.items():
                scores=torch.empty(len(data["lengths"]),device=dev)
                for rows,width in E.batches(indices,data["lengths"],batch*2):
                    idx=torch.as_tensor(rows,device=dev,dtype=torch.long)
                    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=bf):
                        scores[idx]=model(data,idx,width).sigmoid()
                    E.yield_gpu()
                results[name].append(scores[torch.as_tensor(indices,device=dev)].cpu().numpy())
        mean=running.item()/len(fit_ids)
        assert np.isfinite(mean)
        print(f"epoch {epoch+1}  loss {mean:.5f}  {time.monotonic()-start:.1f} s",flush=True)
    return {k:np.stack(v) for k,v in results.items()}

def fingerprint(frames,tables,extra):
    h=hashlib.sha256(extra.encode())
    for name in frames:
        f=frames[name]
        h.update(f[["chat_id","payload"]].to_csv(index=False,lineterminator="\n").encode())
        if name=="train":
            h.update(f["target"].to_csv(index=False,lineterminator="\n").encode())
        h.update(tables[name][["row","price","turn","value"]].to_csv(index=False,lineterminator="\n").encode())
    return h.hexdigest()[:16]

def add_rows(data,extra):
    import torch
    assert data["pad"]==extra["pad"]
    out={key:torch.cat((data[key],extra[key]),0) for key in ["ids","num","focus"]}
    out["lengths"]=np.concatenate((data["lengths"],extra["lengths"]))
    out["pad"]=data["pad"]
    return out

def cv(frames,tables,cache,large=False,augment=False,seed=42,epochs=4,extra_rows=None):
    name=("base" if large else "tiny")+("_aug" if augment else "_raw")+str(seed)
    if extra_rows is not None:
        assert not augment
        import json
        digest=hashlib.sha256()
        for i in range(4):
            for row in extra_rows[i].itertuples(index=False):
                digest.update(json.dumps([row.messages,row.target,row.source],ensure_ascii=False).encode())
        name+="_extra"+digest.hexdigest()[:12]
    token=fingerprint(frames,tables,f"chrono-v1-{name}-{epochs}")
    cache=Path(cache)
    cache.mkdir(parents=True,exist_ok=True)
    files=[cache/f"{name}_{token}_{k}.npz" for k in range(4)]
    use_gpu=not all(file.is_file() for file in files)
    if use_gpu:
        import torch
        from transformers import BertTokenizer
        E.reproducible_gpu()
        if not torch.cuda.is_available():
            raise RuntimeError("Нужен PyTorch с CUDA")
        E.cool_if_needed()
        device=torch.device('cuda')
        source=E.base_source() if large else None
        tokenizer=BertTokenizer.from_pretrained(source,local_files_only=True) if large else E.prepare_gpu()[0]
        data={}
        for part in frames:
            data[part]=encode(frames[part],tables[part],tokenizer,device)
            print("encoded",part,len(tables[part]),flush=True)
        train=data["train"]
        alternative=encode(frames["train"],tables["train"],tokenizer,device,True) if augment else None
    y=C.candidate_labels(frames["train"],tables["train"])
    folds=C.candidate_folds(frames["train"],tables["train"])
    result={"train":np.full((epochs,len(y)),np.nan,dtype=np.float32)}
    for part in frames:
        if part!="train":
            result[part]=[]
    for k in range(4):
        fit_ids=np.flatnonzero(folds!=k)
        valid_ids=np.flatnonzero(folds==k)
        file=files[k]
        print(f"{name} fold {k+1} / 4",flush=True)
        if file.is_file():
            with np.load(file,allow_pickle=False) as raw:
                scores={key:raw[key] for key in raw.files}
            print("Loaded",file.name,flush=True)
        else:
            parts={part:(d,valid_ids if part=='train' else np.arange(len(tables[part]))) for part,d in data.items()}
            fit_data,fit_y=train,y
            if extra_rows is not None and len(extra_rows[k]):
                from money import extract
                extra=extra_rows[k]
                held=set(tables["train"].row.to_numpy()[valid_ids])
                assert not held.intersection(extra.source)
                assert set(extra.source)<=set(tables["train"].row.to_numpy()[fit_ids])
                table_extra=C.candidate_table(extra,extract)
                encoded=encode(extra,table_extra,tokenizer,device)
                fit_data=add_rows(train,encoded)
                fit_y=np.concatenate((y,C.candidate_labels(extra,table_extra)))
                fit_ids=np.r_[fit_ids,np.arange(len(y),len(fit_y))]
                print("Extra train conversations",len(extra),"candidates",len(table_extra),flush=True)
            scores=fit(fit_data,fit_y,fit_ids,parts,source,seed+k,alternative,large,epochs)
            del fit_data,fit_y
            temp=file.with_suffix('.tmp.npz')
            np.savez(temp,**scores)
            temp.replace(file)
        assert scores.keys()==frames.keys()
        for part,p in scores.items():
            expected=len(valid_ids) if part=="train" else len(tables[part])
            assert p.shape==(epochs,expected) and np.isfinite(p).all()
            if part=='train':
                result[part][:,valid_ids]=p
            else:
                result[part].append(p)
        if use_gpu:
            torch.cuda.empty_cache()
    assert np.isfinite(result['train']).all()
    return {part:(values if part=="train" else np.mean(values,axis=0)) for part,values in result.items()}
