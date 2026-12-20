"""Получение CSV и запуск контролируемых экспериментов с аугментацией."""
from __future__ import annotations
import argparse
from hashlib import sha256
from pathlib import Path
import json
import sys
import os

import numpy as np
import core as C
import encoders as E
import money, neural, text_trees
import augmentation
from paraphrases import folds

CUTS=dict(zip(C.verticals,[.45,.45,.40,.30]))
TINY_CUTS=dict(zip(C.verticals,[.50,.35,.30,.25]))

def build(archive):
    train,val,test=C.load_data(archive)
    assert len(test)==3349 and len(val)==3621 and len(train)==19860
    assert not set(test.chat_id).intersection(train.chat_id) and not set(test.chat_id).intersection(val.chat_id)
    frames={"train":train,"val":val,"test":test}
    tables={k:C.candidate_table(f,money.extract) for k,f in frames.items()}
    for key in ("train","val"):
        frame=frames[key]
        table=tables[key]
        labels=C.candidate_labels(frame,table).astype(bool)
        print(key,"Предложено точных фрагментов",table.row[labels].nunique(),"из",frame.target.ne("NONE").sum(),flush=True)
    return frames,tables

def cpu(frames,tables,cache):
    token=neural.fingerprint(frames,tables,"text-tree-2026-v2")
    path=cache/f"trees_{token}.npz"
    if path.exists():
        with np.load(path,allow_pickle=False) as z:
            return {k:z[k] for k in z.files}
    y=C.candidate_labels(frames["train"],tables["train"])
    part_ids=C.candidate_folds(frames["train"],tables["train"])
    features={k:text_trees.make_features(frames[k],tables[k]) for k in frames}
    text={}
    for kind in ["stem","local","dialogue"]:
        print("Текстовые признаки",kind,flush=True)
        text[kind]=text_trees.crossfit(kind,frames,tables,features,part_ids,y)
    result=text_trees.trees_cv(tables,features,part_ids,y,text)
    np.savez(path,**result)
    return result

def ensemble(tree,base):
    return {k:.50*tree[k].mean(0)+.50*base[k][-2:].mean(0) for k in tree}

def hybrid(tables,copied,rewritten,base):
    """По одному правилу для категории, без поправок для отдельных диалогов."""
    combined={}
    for k,t in tables.items():
        realty=t.category.eq("Realty").to_numpy()
        services=t.category.eq("Services").to_numpy()
        tree=np.where(realty,rewritten[k].mean(0),copied[k].mean(0))
        weight=np.where(services,.60,.50)
        combined[k]=weight*tree+(1-weight)*base[k][-2:].mean(0)
    return combined,dict(CUTS,Services=.40)

def choose(frame,table,scores,cuts):
    return C.apply_thresholds(frame,table,C.enforce_rules(table,scores),cuts)

def evaluate(frames,tables,scores,cuts,description):
    guesses={k:choose(frames[k],tables[k],scores[k],cuts) for k in frames}
    print(description)
    for k in ['train','val']:
        print('OOF' if k=='train' else 'val',C.evaluate(frames[k],guesses[k]).round(6).to_dict(),
              "ошибок",int((guesses[k]!=frames[k].target.to_numpy()).sum()),flush=True)
    return guesses

def compared(frames,original,extra):
    split=folds(frames['train'])
    for k in ['train','val']:
        a,b=original[k],extra[k]
        print(k,'изменение F1 и интервал по парному бутстрэпу')
        print(C.paired_delta(frames[k],a,b).round(6).to_string())
        if k=='train':
            print('Изменения Macro-F1 по разбиениям',[
                round(float(C.evaluate(frames[k].loc[split==i],b[split==i]).iloc[-1]-
                            C.evaluate(frames[k].loc[split==i],a[split==i]).iloc[-1]),5) for i in range(4)])

def compare_trees(frames,tables,cache,extra):
    import augmented_trees
    base=neural.cv(frames,tables,cache,large=True,epochs=3)
    trees=cpu(frames,tables,cache)
    features={k:text_trees.make_features(frames[k],tables[k]) for k in frames}
    reference={}
    models={'исходный':None,'перефразирование':extra,
            'повторение':augmentation.duplicates(frames['train'],extra)}
    for method,rows in models.items():
        variant=trees if rows is None else augmented_trees.augmented_cv(frames,tables,features,rows)
        options={'LightGBM':{k:x.mean(0) for k,x in variant.items()},
                 'LightGBM + RuBERT-base':ensemble(variant,base)}
        for label,scores in options.items():
            pred=evaluate(frames,tables,scores,CUTS,label+' / '+method)
            if rows is None:
                reference[label]=pred
            else:
                compared(frames,reference[label],pred)

def augmented_rows(args,frames,tables,cache):
    path=cache/'qwen_verified.jsonl'
    if args.generate or not path.is_file():
        import qwen_local
        import torch, gc
        raw=cache/'qwen_pairs.jsonl'
        qwen_local.generate_training(frames['train'],args.qwen,raw,limit=360,batch_size=18)
        gc.collect()
        torch.cuda.empty_cache()
        qwen_local.verify_targets(frames['train'],args.qwen,raw,path)
        gc.collect()
        torch.cuda.empty_cache()
    extra,stats=augmentation.confirmed_rows(frames,tables,path)
    print(json.dumps(stats,ensure_ascii=False,indent=2))
    return extra

def export_trees(args,frames,tables,cache):
    """Экспорт прогнозов с повторами исходных чатов, перефразировками или выбором модели по категории."""
    import augmented_trees
    if args.mode=="trees-copy" and not args.generate:
        path=Path(__file__).with_name('training_selection.json')
        extra=augmentation.selected_originals(frames,tables,json.loads(path.read_text(encoding="utf-8")))
    else:
        extra=augmented_rows(args,frames,tables,cache)
        if args.mode=="trees-copy":
            extra=augmentation.duplicates(frames['train'],extra)
            records=augmentation.read_lines(cache/'qwen_verified.jsonl')
            summary=augmentation.selection_summary(records)
            replay=augmentation.selected_originals(frames,tables,summary)
            if all(replay[k].equals(extra[k]) for k in extra):
                (cache/'training_selection.json').write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print("Повторов или перефразировок по частям", [len(extra[k]) for k in range(4)],flush=True)
    features={k:text_trees.make_features(frames[k],tables[k]) for k in frames}
    trees=augmented_trees.augmented_cv(frames,tables,features,extra)
    base=neural.cv(frames,tables,cache,large=True,epochs=3)
    if args.mode=="hybrid":
        copies=augmentation.duplicates(frames['train'],extra)
        copied=augmented_trees.augmented_cv(frames,tables,features,copies)
        scores,cuts=hybrid(tables,copied,trees,base)
    else:
        scores,cuts=ensemble(trees,base),CUTS
    pred=evaluate(frames,tables,scores,cuts,args.mode)
    C.export_answer(frames['test'],pred['test'],args.output)

def run_experiment(args,frames,tables,cache):
    extra=augmented_rows(args,frames,tables,cache)
    if args.mode=="compare-trees":
        return compare_trees(frames,tables,cache,extra)
    large=args.mode=="compare-base"
    models={"исходный":None,"перефразирование":extra}
    if not large:
        models["повторение"]=augmentation.duplicates(frames['train'],extra)
    else:
        trees=cpu(frames,tables,cache)
    reference={}
    for method,rows in models.items():
        scores=neural.cv(frames,tables,cache,large=large,epochs=3 if large else 4,extra_rows=rows)
        configurations={"RuBERT-base" if large else "RuBERT-tiny2":
                          ({k:p[-2:].mean(0) if large else p[-1] for k,p in scores.items()},
                           CUTS if large else TINY_CUTS)}
        if large:
            configurations['LightGBM + RuBERT-base']=(ensemble(trees,scores),CUTS)
        for label,(preds,cuts) in configurations.items():
            current=evaluate(frames,tables,preds,cuts,label+' / '+method)
            if rows is None:
                reference[label]=current
            else:
                compared(frames,reference[label],current)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",type=Path,required=True,help="Исходный архив с train.csv, val.csv и test.csv")
    parser.add_argument("--output",type=Path,default=Path("answer.csv"))
    parser.add_argument("--cache",type=Path,default=Path(".cache_price"))
    parser.add_argument("--mode",choices=["benchmark","contextual","trees-copy","trees-qwen","hybrid",
                                         "compare-tiny","compare-base","compare-trees"],default="benchmark")
    parser.add_argument("--base-weights",type=Path,default=Path("rubert_base"))
    parser.add_argument("--tiny-weights",type=Path,default=Path("rubert_tiny2"))
    parser.add_argument("--qwen",type=Path,default=Path("qwen4"))
    parser.add_argument("--generate",action="store_true",help="Сгенерировать реплики для сравнения")
    parser.add_argument("--pause-ms",type=int,default=70)
    parser.add_argument("--cool-at",type=int,default=None,help="Приостановить расчёт при заданной температуре GPU")
    args=parser.parse_args()
    if not args.data.is_file() or args.output.suffix.lower()!=".csv" or args.output.resolve()==args.data.resolve():
        parser.error("Нужен существующий архив и отдельный CSV для результата")
    if args.pause_ms<0 or (args.cool_at is not None and args.cool_at<10):parser.error("Некорректные паузы")
    E.COOL_AT=args.cool_at
    E.GPU_PAUSE_MS=args.pause_ms
    os.environ["AVITO_RUBERT_BASE"]=str(args.base_weights.resolve())
    os.environ["AVITO_RUBERT"]=str(args.tiny_weights.resolve())
    cache=args.cache
    cache.mkdir(parents=True,exist_ok=True)
    print("SHA-256 архива",sha256(args.data.read_bytes()).hexdigest(),flush=True)
    frames,tables=build(args.data)
    if args.mode in ("trees-copy","trees-qwen","hybrid"):
        return export_trees(args,frames,tables,cache)
    if args.mode.startswith("compare"):
        run_experiment(args,frames,tables,cache)
        return
    trees=cpu(frames,tables,cache)
    scores=neural.cv(frames,tables,cache,large=True,epochs=3)
    original=ensemble(trees,scores)
    pred=evaluate(frames,tables,original,CUTS,"LightGBM + RuBERT-base")
    if args.mode=="contextual":
        from semantic import evaluate_model
        scores=evaluate_model(frames,tables,original,cache,args.qwen)
        current=evaluate(frames,tables,scores,CUTS,"Ансамбль с признаками Qwen")
        compared(frames,pred,current)
        pred=current
    C.export_answer(frames["test"],pred["test"],args.output)

if __name__=="__main__":
    main()
