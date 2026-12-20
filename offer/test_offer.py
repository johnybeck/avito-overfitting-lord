"""Проверки на искусственных репликах. Архив, веса и GPU не нужны."""
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import pandas as pd
from scipy import sparse
import augmented_trees
import semantic

import augmentation as A
import core as C
import paraphrases as P
from money import money_candidates, extract
from solve import ensemble, choose, hybrid, CUTS

def sample(text, price="12 500", category="Realty", side=False):
    return SimpleNamespace(messages=[dict(text=text,side=side)],target=price,vertical=category)

def req(text="Я предлагаю вам 12 500",price="12 500"):
    task=P.request_for(0,sample(text,price))
    assert task is not None
    return task

class MoneyTests(unittest.TestCase):
    def test_category_mix(self):
        tables={"val":pd.DataFrame({"category":C.verticals})}
        base={"val":np.array([[.9]*4,[.2]*4,[.4]*4])}
        copied={"val":np.array([[.5]*4,[.9]*4])}
        rewritten={"val":np.array([[.2]*4,[.2]*4])}
        scores,cuts=hybrid(tables,copied,rewritten,base)
        np.testing.assert_allclose(scores["val"],[.50,.50,.25,.54])
        self.assertEqual(cuts["Services"],.40)
        self.assertEqual(CUTS["Services"],.30)

    def test_exact_slice(self):
        for text,price in [("Готов дать 1 200 000 рублей", "1 200 000 рублей"),
                           ("Внесу 12 500", "12 500"),("Тогда 15к?", "15к")]:
            span,_=money_candidates(text)[0]
            self.assertEqual(span[0],price)
            self.assertEqual(text[span.start():span.end()],price)

    def test_seller_excluded(self):
        chat=[dict(side=True,text="Хотелось бы 16000"),dict(side=False,text="А за 14000 согласны?")]
        self.assertEqual([x[1][0] for x in extract(chat)],["14000"])

    def test_wrong_spelling_and_none(self):
        self.assertEqual(C.exact_f1(["500","NONE"],["500р","NONE"]),0)
        self.assertAlmostEqual(C.exact_f1(["500","NONE","600"],["500","900","NONE"]),.5)

    def test_no_candidate_and_discount(self):
        frame=pd.DataFrame([vars(sample(msg)) for msg in ("Благодарю","Скидка на 1500","Предлагаю 13000")])
        table=C.candidate_table(frame,extract)
        self.assertEqual(choose(frame,table,np.ones(len(table)),CUTS).tolist(),["NONE","NONE","13000"])

    def test_average_epochs(self):
        a=ensemble({"val":np.array([[.2],[.4],[.6]])},{"val":np.array([[0],[.7],[.9]])})
        np.testing.assert_allclose(a["val"],[.6])

class SemanticTests(unittest.TestCase):
    def test_mask_and_prompt(self):
        examples=[vars(sample("Могу за 12500",category=v)) for v in C.verticals]
        frame=pd.DataFrame(examples)
        table=C.candidate_table(frame,extract)
        self.assertEqual(semantic.selected(table).tolist(),[False,False,True,True])
        r=list(table.itertuples(index=False))[-1]
        prompt=semantic.context(frame.messages.iat[-1],r)
        self.assertIn("[[12500]]",prompt)
        self.assertIn("Покупатель",prompt)
        self.assertNotIn("12 500",prompt)

    def test_no_change_outside_mask(self):
        original={"val":np.array([.2,.3,.4,.5])}
        records={"val":{"rows":np.array([2,3])}}
        scores={"val":np.array([.6,.7])}
        mixed=semantic.combine(original,records,scores,.45)
        np.testing.assert_allclose(mixed["val"],[.2,.3,.49,.59])
        np.testing.assert_allclose(original["val"],[.2,.3,.4,.5])

class AugmentationTests(unittest.TestCase):
    def test_change_only_buyers_phrase(self):
        row=sample("Я предлагаю вам 12 500")
        row.messages.append(dict(text="А мне нужно 15500",side=True))
        task=P.request_for(0,row)
        text,reason=P.check_text(task,"Предлагаю вам сумму [X]")
        self.assertEqual(reason,"ok")
        result=P.augment_one(row,task,text)
        self.assertEqual(result["messages"][0]["text"],"Предлагаю вам сумму 12 500")
        self.assertEqual(result["messages"][1],row.messages[1])
        self.assertEqual(row.messages[0]["text"],"Я предлагаю вам 12 500")
        self.assertEqual(result["target"],"12 500")

    def test_roles_categories_and_target(self):
        for row in [sample("Я предлагаю вам 12 500",side=True),
                    sample("Я предлагаю вам 12 500",category="Goods"),
                    sample("Я предлагаю вам 12 500",price="12500"),
                    sample("Могу дать 10000 или 12 500")]:
            self.assertIsNone(P.request_for(0,row))

    def test_no_extra_numbers(self):
        for text in ("", "Готов за 10000", "Предлагаю [X] или [X]", "Предлагаю [X] за 2 дня",
                     "Предлагаю [X]?", "Я предлагаю вам [X]!", "Я не предлагаю вам [X]"):
            self.assertIsNone(P.check_text(req(),text)[0])

    def test_hard_negative(self):
        task=req("Доставка стоит 1200?", "NONE")
        restored,status=P.check_text(task,"Сколько стоит доставка, [X]?")
        self.assertEqual((restored,status),("Сколько стоит доставка, 1200?","ok"))
        for candidate in ["Доставка стоит [X]", "Предлагаю [X]?", "Заберу за [X] с доставкой?"]:
            self.assertIsNone(P.check_text(task,candidate)[0])

    def test_held_out_rejection(self):
        with self.assertRaises(ValueError):
            P.training_rows(None,[req()],{0},{})

    def test_inner_folds_keep_synthetic_and_source_together(self):
        # 0 — внешний фолд, -1 — val или test. Последние две строки имитируют синтетику.
        groups=np.array([0,1,1,2,3,-1,-1,1,2])
        values=sparse.csr_matrix(np.arange(len(groups))[:,None])
        labels=(np.arange(len(groups))%2).astype(int)
        def verify(train,y,inputs):
            train_ids=train.toarray().ravel()
            hold_ids=inputs.toarray().ravel()
            self.assertTrue(set(groups[train_ids]).isdisjoint({-1,0}))
            self.assertTrue(set(groups[train_ids]).isdisjoint(groups[hold_ids]))
            self.assertTrue(np.array_equal(labels[train_ids],y))
            return hold_ids.astype(float)
        with patch("text_trees.char_scores",side_effect=verify):
            z=augmented_trees.text_scores(values,"local",groups,labels,0)
        np.testing.assert_array_equal(z,np.arange(len(groups)))

    def test_duplicate_normalization(self):
        left=sample(" Возьму  всЁ ")
        self.assertEqual(P.identity(left.messages),P.identity(sample("возьму все").messages))
        self.assertNotEqual(P.identity(left.messages),P.identity(sample("возьму все",side=True).messages))

    def test_split_isolation_and_repeat_control(self):
        train=pd.DataFrame([vars(sample(f"Предлагаю сумму {8000+i}",str(8000+i))) for i in range(12)])
        ids=P.folds(train)
        table=C.candidate_table(train,extract)
        by_fold,requests=P.plan(train,ids)
        for k,tasks in by_fold.items():
            self.assertTrue(all(ids[t.index]!=k for t in tasks))
        external=pd.DataFrame([vars(sample("Могу предложить вам 8000","8000"))])
        frames={"train":train,"val":external,"test":external.drop(columns="target")}
        records=[dict(key=key,response="Могу предложить вам [X]",accepted=True,reason="ok",
                      verified=1,target_ok=.97) for key in requests]
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"qwen_verified.jsonl"
            path.write_text("\n".join(map(json.dumps,records)),encoding="utf-8")
            kept,stats=A.confirmed_rows(frames,{"train":table},path)
            self.assertEqual(stats["distinct"],11)
            copied=A.duplicates(train,kept)
            for k,extra in kept.items():
                self.assertNotIn(0,extra.source.to_list())
                self.assertFalse((ids[extra.source]==k).any())
                self.assertEqual(extra.target.to_list(),copied[k].target.to_list())
                self.assertEqual(extra.source.to_list(),copied[k].source.to_list())

    def test_training_selection_is_fold_safe(self):
        train=pd.DataFrame([vars(sample(f"Предлагаю сумму {8000+i}",str(8000+i))) for i in range(12)])
        ids=P.folds(train)
        table=C.candidate_table(train,extract)
        splits,requests=P.plan(train,ids)
        accepted={key:dict(accepted=(req.index%2==0)) for key,req in requests.items()}
        mask=A.selection_summary(accepted)
        outside=pd.DataFrame([vars(sample("Другая фраза 7100","7100"))])
        frames={"train":train,"val":outside,"test":outside.drop(columns="target")}
        copies=A.selected_originals(frames,{"train":table},mask)
        for k,rows in copies.items():
            expected=[r.index for r in splits[k] if r.index%2==0]
            self.assertEqual(rows.source.tolist(),expected)
            self.assertFalse((ids[rows.source]==k).any())
            self.assertEqual(rows.messages.tolist(),train.iloc[expected].messages.tolist())
        for invalid in [dict(mask,accepted="1"),dict(mask,request_set_sha256="wrong")]:
            with self.assertRaises(ValueError):
                A.selected_originals(frames,{"train":table},invalid)

if __name__=="__main__":
    unittest.main()
