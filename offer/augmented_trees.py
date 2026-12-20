"""Дополнительный опыт. Обучение текстовых моделей и LightGBM с репликами Qwen."""
import numpy as np
from scipy import sparse
import core as C
import text_trees as T
import paraphrases as P
from money import extract

def text_scores(matrix,kind,group,y,outer):
    out=np.full(matrix.shape[0],np.nan,np.float32)
    def score(fit,hold):
        if kind=="stem":
            return C.learn_text(matrix[fit],y[fit]).decision_function(matrix[hold])
        return T.char_scores(matrix[fit],y[fit],matrix[hold])
    for fold in range(4):
        if fold==outer:
            continue
        fit=np.flatnonzero((group>=0)&(group!=outer)&(group!=fold))
        hold=np.flatnonzero(group==fold)
        out[hold]=score(fit,hold)
    fit=np.flatnonzero((group>=0)&(group!=outer))
    hold=np.flatnonzero((group<0)|(group==outer))
    out[hold]=score(fit,hold)
    assert np.isfinite(out).all()
    return out

def augmented_cv(frames,tables,features,extras,parameters=T.PARAMETERS):
    """И у исходной, и у перефразированной версии чата один номер части на обоих уровнях."""
    parts=list(frames)
    assert parts==['train','val','test']
    n=len(tables['train'])
    total=sum(map(len,tables.values()))
    by_chat=P.folds(frames['train'])
    original=by_chat[tables['train'].row.to_numpy()]
    target=C.candidate_labels(frames['train'],tables['train'])
    sums=np.zeros((len(parameters),total))
    streams=('stem','local','dialogue')
    # Хэширование не использует частоты корпуса и метки.
    raw={name:T.raw_matrix(name,frames,tables,features) for name in streams}
    for outer in range(4):
        extra=extras[outer]
        assert not np.any(by_chat[extra.source.to_numpy()]==outer)
        tb=C.candidate_table(extra,extract)
        ft=T.make_features(extra,tb)
        original_row=extra.source.to_numpy()[tb.row.to_numpy()]
        extra_ids=by_chat[original_row]
        group=np.r_[original,np.full(total-n,-1),extra_ids]
        labels=np.r_[target,np.full(total-n,-1),C.candidate_labels(extra,tb)]
        fit=np.flatnonzero((group>=0)&(group!=outer))
        hold=np.flatnonzero((group<0)|(group==outer))
        assert np.all(labels[fit]>=0)
        assert np.max(hold)<total
        # Словарь строим по fit. Порог встречаемости применяется в tree_predict.
        from sklearn.feature_extraction import DictVectorizer
        vectorizer=DictVectorizer(dtype=np.float32)
        all_features=[d for key in parts for d in features[key][0]]+ft[0]
        vectorizer.fit([all_features[j] for j in fit])
        blocks=[vectorizer.transform(all_features)]
        order=[tables[part] for part in parts]+[tb]
        sizes=[len(t) for t in order]
        for kind in streams:
            m=T.raw_matrix(kind,{'aug':extra},{'aug':tb},{'aug':ft})
            matrix=sparse.vstack([raw[kind],m],format='csr')
            scores=text_scores(matrix,kind,group,labels,outer)
            chunks=np.split(scores,np.cumsum(sizes)[:-1])
            blocks.append(np.vstack([T.competition(t,s) for t,s in zip(order,chunks)]))
            del matrix
        x=sparse.hstack(blocks,format='csr',dtype=np.float32)
        preds=T.tree_predict(x,labels,fit,hold,parameters)
        sums[:,hold]+=preds/np.where(hold<n,1,4)
        print("Augmented LightGBM",outer+1,len(fit),flush=True)
    return dict(zip(parts,np.split(sums,np.cumsum([len(tables[k]) for k in parts])[:-1],axis=1)))
