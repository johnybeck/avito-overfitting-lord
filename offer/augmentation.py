"""Отбор синтетики для каждого фолда отдельно, проверка пересечений и контроль дубликатов."""
from pathlib import Path
from hashlib import sha256
from collections import Counter
import json
import numpy as np
from paraphrases import identity,training_rows,folds,plan
import core as C

def read_lines(path):
    rows=[json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line]
    result={r['key']:r for r in rows}
    assert len(result)==len(rows)
    return result

def confirmed_rows(frames,tables,path,limit=360,require_full=True):
    train=frames["train"]
    ids=folds(train)
    fold_ids=C.candidate_folds(train,tables['train'])
    assert np.array_equal(fold_ids,ids[tables["train"].row.to_numpy()])
    splits,requests=plan(train,ids,limit)
    records=read_lines(path)
    if require_full:
        if set(records)!=set(requests):
            raise ValueError(f"Готово {len(records)} реплик из {len(requests)}, нужна полная генерация")
    counts=Counter()
    for key,item in records.items():
        req=requests[key]
        if item['accepted']:
            assert item.get('verified',0)>=.75
            assert item.get('target_ok',0)>=.70
            counts[req.group]+=1
    print("Accepted before deduplication",sum(counts.values()),dict(counts),flush=True)
    by_split={k:{identity(x) for x in df.messages} for k,df in frames.items()}
    protected=set.union(*by_split.values())
    train_id=train.messages.map(identity)
    external=by_split["val"] | by_split["test"]
    kept={}; sources=set(); rewrites=set()
    stats={}
    for k in range(4):
        held=set(np.flatnonzero(ids==k))
        raw=training_rows(train,splits[k],held,records)
        assert not held.intersection(raw.source)
        sig=raw.messages.map(identity)
        # Сравниваем только отпечатки входов. Метки внешних выборок не читаются.
        forbidden=external | set(train_id[ids==k])
        orig=raw.source.map(train_id)
        filtered=raw.loc[~sig.isin(protected) & ~orig.isin(forbidden)].reset_index(drop=True)
        assert set(filtered.messages.map(identity)).isdisjoint(protected)
        assert set(filtered.source.map(train_id)).isdisjoint(forbidden)
        assert set(filtered.source).isdisjoint(held)
        assert all(m==train.target.iat[i] for i,m in zip(filtered.source,filtered.target))
        assert not filtered.source.duplicated().any()
        assert set(filtered.vertical).issubset({"Services","Realty"})
        kept[k]=filtered
        sources.update(filtered.source)
        rewrites.update(filtered.messages.map(identity))
        n=Counter((v,"NONE" if t=="NONE" else "price") for v,t in zip(filtered.vertical,filtered.target))
        stats[k]={f"{a}_{b}":v for (a,b),v in n.items()}
        print("Fold",k+1,"kept",len(filtered),"excluded overlaps",len(raw)-len(filtered),stats[k],flush=True)
    print("Unique sources",len(sources),"rewrites",len(rewrites),flush=True)
    return kept,dict(requests=len(requests),accepted=sum(counts.values()),sources=len(sources),
                     distinct=len(rewrites),by_fold=stats,
                     checks=dict(Counter(r['reason'] for r in records.values())))

def duplicates(frame,kept):
    """Контроль числа примеров. Вместо перефразировок повторяем те же исходные диалоги."""
    result={}
    for k,rows in kept.items():
        base=frame.iloc[rows.source.to_numpy()][["messages","target","vertical"]].copy().reset_index(drop=True)
        base['source']=rows.source.to_numpy()
        result[k]=base
    return result

def selection_summary(records):
    """Маска отбора для воспроизведения повторов без публикации реплик."""
    keys=sorted(records)
    return {
        "request_set_sha256":sha256("".join(keys).encode("ascii")).hexdigest(),
        "accepted":"".join("1" if records[key]["accepted"] else "0" for key in keys),
    }

def selected_originals(frames,tables,selection):
    """Восстанавливаем отбор только среди допустимых источников конкретного разбиения."""
    train=frames["train"]
    ids=folds(train)
    assert np.array_equal(C.candidate_folds(train,tables['train']),ids[tables['train'].row.to_numpy()])
    splits,requests=plan(train,ids)
    keys=sorted(requests)
    bits=selection["accepted"]
    if (selection["request_set_sha256"]!=sha256("".join(keys).encode("ascii")).hexdigest()
            or len(keys)!=len(bits) or set(bits)-set("01")):
        raise ValueError("Маска отбора не соответствует обучающему набору")
    chosen={key for key,bit in zip(keys,bits) if bit=="1"}
    fingerprints=train.messages.map(identity)
    external={identity(chat) for part in ("val","test") for chat in frames[part].messages}
    out={}
    for k,tasks in splits.items():
        sources=[t.index for t in tasks if t.key in chosen]
        forbidden=external | set(fingerprints[ids==k])
        assert len(set(sources))==len(sources) and not (ids[sources]==k).any()
        assert forbidden.isdisjoint(fingerprints.iloc[sources])
        rows=train.iloc[sources][["messages","target","vertical"]].copy().reset_index(drop=True)
        rows["source"]=sources
        out[k]=rows
    return out
