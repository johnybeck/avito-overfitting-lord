"""Текстовые оценки и LightGBM с внутренним разбиением по диалогам."""
from __future__ import annotations
from collections import defaultdict
from itertools import combinations
import gc
import numpy as np
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import HashingVectorizer,TfidfTransformer
from sklearn.linear_model import LogisticRegression
from scipy import sparse
from lightgbm import LGBMClassifier
import core as C
import signals


def make_features(frame,table):
    extra,local,discourse=signals.make(frame,table)
    return C.combine(C.all_features(frame,table),extra),local,discourse

def indices(frame,table):
    return C.candidate_folds(frame,table)

def char_scores(train,y,inputs):
    # Отбор n-грамм, IDF и коэффициенты регрессии оцениваем только по обучающей части.
    keep=np.bincount(train.indices,minlength=train.shape[1])>=4
    tfidf=TfidfTransformer(sublinear_tf=True)
    x=tfidf.fit_transform(train[:,keep])
    model=LogisticRegression(C=8.,solver='liblinear',dual=True,max_iter=400,random_state=42)
    model.fit(x,y)
    return model.decision_function(tfidf.transform(inputs[:,keep]))

def raw_matrix(kind,frames,tables,features):
    mats=[]
    for part in frames:
        if kind=='stem':
            m=C.text_matrix(frames[part],tables[part])
        else:
            vec=HashingVectorizer(analyzer="char",ngram_range=(2,5),n_features=2**20,norm=None,
                                  alternate_sign=False,lowercase=False,dtype=np.float32)
            m=vec.transform(features[part][1 if kind=="local" else 2])
        mats.append(m)
    return sparse.vstack(mats,format="csr")

def crossfit(kind,frames,tables,features,folds,y):
    # Внутри внешнего разбиения исключаем и его целиком, и текущую часть второго уровня.
    # Одна подгонка даёт прогнозы для обеих частей пары.
    x=raw_matrix(kind,frames,tables,features)
    def score(i,j):
        if kind=='stem':
            return C.learn_text(x[i],y[i]).decision_function(x[j])
        return char_scores(x[i],y[i],x[j])
    internal=np.full((4,x.shape[0]),np.nan,dtype=np.float32)
    for i,j in combinations(range(4),2):
        fit=np.flatnonzero((folds!=i)&(folds!=j))
        a=np.flatnonzero(folds==i)
        b=np.flatnonzero(folds==j)
        raw=score(fit,np.r_[a,b])
        internal[j,a]=raw[:len(a)]
        internal[i,b]=raw[len(a):]
    for i in range(4):
        fit=np.flatnonzero(folds!=i)
        hold=np.r_[np.flatnonzero(folds==i),np.arange(len(folds),x.shape[0])]
        internal[i,hold]=score(fit,hold)
    assert np.isfinite(internal).all()
    return internal

def competition(table,z):
    # Идентичные строки в одном диалоге не могут конкурировать друг с другом.
    cohort=table[["row","price","value","turn"]].copy()
    cohort["logit"]=z
    top=cohort.sort_values("logit",ascending=False,kind="stable").drop_duplicates(["row","price"])
    first=top.drop_duplicates("row").set_index("row")
    second=top[top.duplicated("row")].drop_duplicates("row").set_index("row")
    first_value=cohort.row.map(first["logit"])
    lead=cohort.price==cohort.row.map(first.price)
    other=first_value.where(~lead,cohort.row.map(second.logit)).fillna(-12)
    high=np.full(len(z),-12.,dtype=np.float32)
    later=np.full(len(z),-12.,dtype=np.float32)
    for ids in cohort.groupby("row",sort=False).indices.values():
        if len(ids)<2:continue
        values=cohort.value.to_numpy()[ids]
        turns=cohort.turn.to_numpy()[ids]
        for j,index in enumerate(ids):
            high[index]=z[ids[values>values[j]]].max(initial=-12.)
            later[index]=z[ids[turns>turns[j]]].max(initial=-12.)
    return np.column_stack((z,other,z-other,first_value,lead,high,later,z-high,z-later)).astype(np.float32)

def feature_matrix(features,parts):
    vec=DictVectorizer(dtype=np.float32)
    train=vec.fit_transform(features["train"][0])
    keep=np.asarray((train!=0).sum(axis=0)).ravel()>=10
    return sparse.vstack([train[:,keep]]+[vec.transform(features[k][0])[:,keep]
                                        for k in parts if k!="train"],format="csr")

def tree_predict(matrix,y,fit,hold,parameters):
    # Внешний фолд не влияет на отбор столбцов, включая признаки конкурирующих сумм.
    keep=np.asarray((matrix[fit]!=0).sum(axis=0)).ravel()>=10
    matrix=matrix[:,keep].tocsr()
    preds=[]
    for seed,leaves in parameters:
        model=LGBMClassifier(n_estimators=260,learning_rate=.057,num_leaves=leaves,
                        min_child_samples=20,reg_lambda=2.,colsample_bytree=.84,subsample=.9,
                        subsample_freq=1,random_state=seed,n_jobs=3,verbosity=-1,
                        deterministic=True,force_col_wise=True)
        model.fit(matrix[fit],y[fit])
        preds.append(model.booster_.predict(matrix[hold],num_threads=3))
    return np.asarray(preds)

PARAMETERS=[(42,15),(108,24),(63,35)]

def trees_cv(tables,features,folds,y,text,parameters=PARAMETERS):
    parts=list(tables)
    assert parts[0]=='train'
    matrix=feature_matrix(features,parts)
    sizes=[len(tables[k]) for k in parts]
    n=sum(sizes)
    heldout=np.full((len(parameters),n),0.,dtype=np.float64)
    for i in range(4):
        extra=[]
        for name,scores in text.items():
            arrays=np.split(scores[i],np.cumsum(sizes)[:-1])
            extra.append(np.vstack([competition(tables[k],zs) for k,zs in zip(parts,arrays)]))
        x=sparse.hstack([matrix,*extra],format='csr',dtype=np.float32)
        fit=np.flatnonzero(folds!=i)
        valid=np.flatnonzero(folds==i)
        hold=np.r_[valid,np.arange(len(y),n)]
        p=tree_predict(x,y,fit,hold,parameters)
        heldout[:,valid]=p[:,:len(valid)]
        heldout[:,len(y):]+=p[:,len(valid):]/4
        print("Trees",i+1,flush=True)
    assert np.isfinite(heldout).all()
    return dict(zip(parts,np.split(heldout,np.cumsum(sizes)[:-1],axis=1)))
