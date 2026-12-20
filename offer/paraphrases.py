"""Перефразирование только учебных реплик Services и Realty с неизменной разметкой."""
from __future__ import annotations
from dataclasses import dataclass
from collections import Counter
import hashlib
import re
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
import core as C
from money import money_candidates, extract

TYPES=("Services","Realty")
MARKER="[X]"
NEG_PATTERN=re.compile(
    r"скидк|сброс|скин|доплат|прибав|сниз|комисси|залог|предоплат|доставк|пересылк|"
    r"берут|просит|предлагали|предлагают|наш[её]л|продал|купил|взял|покупал|"
    r"стоит|цена|указан|объявлен|дорог|за что|входит|бюджет|выкуп|в месяц|"
    r"сколько|сда[её]те|прода[её]те|по цене|нужно|заявк|оплата|\b(?:за|до|от)\b",re.I)
UNSAFE=re.compile(r"<[^>]*>|\\u[0-9a-f]{4}|https?://|www\.|[\w.]+@|\[\w+\]|(?:\d\D{0,3}){10}|[{}<>]|[|]+",re.I)
CUES={
    "neg": r"\b(?:не|нет|ни|без|нельзя|никак|отказыва\w*|дорог\w*|много)\b",
    "low": r"\b(?:от|минимум|не менее|не меньше|нижн\w* предел)\b",
    "high": r"\b(?:до|максимум|потолок|не больше|не более|не выше|не превыш\w*|в пределах|бюджет\w*|улож\w*|предел\w*)\b",
    "extra": r"\b(?:скид\w*|скин\w*|доплат\w*|добав\w*|сброс\w*|сни[зж]\w*|сверх\w*|дешевле|дороже|нацен\w*|залог\w*|комисс\w*|аванс\w*)\b",
    "delivery":r"\b(?:достав\w*|пересыл\w*|отправк\w*|привез\w*|курьер\w*)\b",
    "reference":r"\b(?:предлагают|предложили|дают|нашли|нашел|нашла|нашёл|у других|уже купил\w*|купил\w*|брал\w*|обошл\w*|заплатил\w*|покупал\w*|взял\w*|в магазине|продают)\b",
    "sale":r"\b(?:продаю|хочу продать|продам|выкуп\w*|выкупите|продать|скуп\w*|у меня заберете)\b",
    "units":r"\b(?:кв|квадрат\w*|метр\w*|час\w*|минут\w*|месяц\w*|сут\w*|чел\w*|штук\w*|тонн\w*|сот\w*|километр\w*|кг|км|шт|день|дня|дней)\b",
}
CUES={k:re.compile(v,re.I) for k,v in CUES.items()}
ACCEPT=re.compile(r"\b(?:заберу|куплю|сниму|беру|возьму|даю|могу предложить|моя цена|предлагаю|заплачу|дам|готов[аы]?|предложу|рассчитываю|могу дать|соглас\w*|бюджет|оплачу|за \[x\] отдадите|давайте за)\b",re.I)
def norm(s):return " ".join(s.casefold().replace("ё","е").split())
def identity(chat):
    return hashlib.sha256(json.dumps([(bool(m["side"]),norm(m["text"])) for m in chat],
                                     ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def folds(frame):
    out=np.full(len(frame),-1,dtype=np.int16)
    strata=frame.vertical+frame.target.eq("NONE").astype(str)
    for k,(_,ids) in enumerate(StratifiedKFold(4,shuffle=True,random_state=C.SEED).split(frame,strata)):
        out[ids]=k
    assert min(out)==0 and max(out)==3
    return out

@dataclass(frozen=True)
class Request:
    index: int
    turn: int
    category: str
    phrase: str
    price: str
    target: str
    focus: str

    @property
    def key(self):
        return hashlib.sha256(json.dumps([self.category,self.phrase,self.price,self.target,self.focus],
                                          ensure_ascii=False).encode()).hexdigest()
    @property
    def group(self):
        return (self.category,"NONE" if self.target=="NONE" else "price")

def request_for(i,row):
    if row.vertical not in TYPES:return None
    opts=[]
    for turn,msg in enumerate(row.messages):
        if msg["side"]:continue
        text=msg["text"]
        if not (9<=len(text)<=160) or UNSAFE.search(text) or "\n" in text:continue
        candidates=money_candidates(text)
        if len(candidates)!=1:continue
        m,value=candidates[0]
        if len(m[0])>28 or value<=0:continue
        phrase=text[:m.start()]+MARKER+text[m.end():]
        if re.search(r"\d",phrase) or len(re.findall(r"[а-яё]{2,}",phrase,re.I))<2:continue
        if row.target!="NONE":
            if m[0]!=row.target:continue
            focus="price"
        else:
            monetary=bool(m["currency"] or m["scale"])
            if not (NEG_PATTERN.search(phrase) or monetary):continue
            if value<50 and not monetary and not re.search(r"\b(?:за|до|цена|от)\b",phrase,re.I):continue
            focus="none"
        # Предпочитаем короткие, но содержательные реплики. Никаких предсказаний на val.
        quality=3*bool(NEG_PATTERN.search(phrase))+bool(m["currency"] or m["scale"])-abs(len(phrase)-51)/100
        opts.append((quality,Request(i,turn,row.vertical,phrase,m[0],row.target,focus)))
    return max(opts,key=lambda z:z[0])[1] if opts else None

def plan(frame,by_chat,limit=360):
    """Каждый запрос создаётся внутри обучающей части. Кэш независимых перефразировок общий."""
    requests={}
    splits={}
    for k in range(4):
        fit=np.flatnonzero(by_chat!=k)
        blocked=set(np.flatnonzero(by_chat==k))
        items={}
        for i in fit:
            row=frame.iloc[i]
            task=request_for(int(i),row)
            if task is None:continue
            items.setdefault(task.group,[]).append(task)
        chosen=[]
        for group,bucket in sorted(items.items()):
            # Стабильная выборка по хэшу. Один и тот же вариант можно повторно взять лишь
            # в тех разбиениях, в которых исходный диалог входит в обучающую часть.
            bucket.sort(key=lambda t:(t.key,t.index))
            chosen.extend(bucket[:limit])
        assert all(t.index not in blocked for t in chosen)
        splits[k]=chosen
        for t in chosen:requests.setdefault(t.key,t)
    return splits,requests

def check_text(task,value):
    raw=value.strip().strip("«»\"“”").strip()
    if raw.count(MARKER)!=1 or len(raw)>220 or "\n" in raw:return None,"format"
    other=raw.replace(MARKER," ")
    if UNSAFE.search(other) or re.search(r"\d",other):return None,"number"
    if re.search(r"(?:реплика|перефраз|ответ|покупатель:|продавец:|вариант:|цена: \[X\]|<\|)",raw,re.I):
        return None,"format"
    if not .48<len(raw)/len(task.phrase)<1.9:return None,"length"
    a,b=norm(task.phrase),norm(raw)
    if re.sub(r"\W+","",a)==re.sub(r"\W+","",b):return None,"copy"
    if ("?" in a)!=("?" in b):return None,"question"
    if ('%' in a)!=('%' in b):return None,"percent"
    for flag,pattern in CUES.items():
        if bool(pattern.search(a))!=bool(pattern.search(b)):return None,flag
    if task.target=="NONE" and (bool(ACCEPT.search(a))!=bool(ACCEPT.search(b))):
        return None,"offer"
    restored=raw.replace(MARKER,task.price)
    if [m[0] for m,_ in money_candidates(restored)]!=[task.price]:
        return None,"span"
    if task.target!="NONE" and task.target not in restored:return None,"target"
    return restored,"ok"

def augment_one(row,task,restored):
    assert not row.messages[task.turn]["side"]
    turns=[dict(m) for m in row.messages]
    original=turns[task.turn]['text']
    assert original==task.phrase.replace(MARKER,task.price)
    turns[task.turn]['text']=restored
    assert [(i,m[0]) for i,m,v in extract(turns)]==[(i,m[0]) for i,m,v in extract(row.messages)]
    if row.target!="NONE":
        assert task.target==row.target and any(row.target in z['text'] and not z['side'] for z in turns)
    assert row.target==task.target
    return dict(vertical=row.vertical,messages=turns,target=row.target,source=task.index)

def training_rows(frame,ids,excluded,records):
    generated=[]; seen=set()
    for task in ids:
        if task.index in excluded:raise ValueError("Held-out source")
        item=records.get(task.key)
        if not item or not item.get("accepted"):continue
        restored,reason=check_text(task,item['response'])
        if reason!="ok":continue
        row=augment_one(frame.iloc[task.index],task,restored)
        sig=identity(row['messages'])
        if sig in seen:continue
        seen.add(sig)
        generated.append(row)
    return pd.DataFrame(generated,columns=['vertical','messages','target','source'])
