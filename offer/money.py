"""Поиск возможных цен. Начало и конец всегда относятся к неизменённой строке покупателя."""
from dataclasses import dataclass
import re
import core

# Базовые правила разбирают обычные числа, суммы прописью и конструкции «миллион 200».
# Дополнительно обрабатываем редкие форматы. Эти шаблоны не отбирают ответы по смыслу.
SPACE = r"[ \t\u00a0\u202f]"
SUFFIX = r"(?:тыс[яа]?ч[аиьеу]?|тыщ[аиу]?|тыс|ты[рч]|тис(?:ич|яч)?|тисяч|тысячь|млн|милл?ион(?:а|ов)?|мил|мл|лям(?:а|ов)?|лимон(?:а|ов)?|[кk]{2}|[ткkм])"
CUR = r"(?:руб(?:л(?:ей|я|ь|я[хм]|и|е)?)?|р[э]?|₽|€|\$|евро|доллар(?:ов|а)?|дирхам(?:а|ов)?)"
UNIT = re.compile(rf"(?P<scale>{SPACE}*(?:[.,]{SPACE}*)?{SUFFIX}(?=\W|$|руб|р\b))?"
                  rf"(?P<currency>{SPACE}*\.?{SPACE}*{CUR}(?![а-яa-z0-9]))?", re.I)
PER = re.compile(rf"(?:/{SPACE}*(?:месяц|мес|час|сутки|м[²2]|кв\.?{SPACE}*м|день|кг)\b"
                 rf"|{SPACE}*за{SPACE}+(?:куб|1{SPACE}*кв\.?{SPACE}*м)\b"
                 rf"|{SPACE}*\+{SPACE}*(?:к/?у|коммуналк[ауи])\b)", re.I)
ODD = re.compile(rf"(?<!\d)(?:\d{{1,4}}(?:{SPACE}*[.,'’:\u00b7]{SPACE}*\d{{3}}(?!\d)){{1,2}}"
                 rf"|\d{{1,3}}(?:{SPACE}+[0-9оО]{{3}}(?![0-9оО])){{1,2}}"
                 rf"|\d{{1,4}}(?:{SPACE}+[.,]{SPACE}*|[.,]{SPACE}+)\d{{1,2}}(?!\d)"
                 rf"|\d{{1,4}}{SPACE}*[оО]{{1,3}}(?!\w))")
MILLIONS = re.compile(r"^(?:м|лям|лимон|[кk]{2})", re.I)
COMPOUND = re.compile(r"(?<!\w)(\d+)\s*(млн|миллиона?|ляма?|миль|[лм])\.?\s*(\d{1,3}(?:[., ]\d{3}))(?!\d)",re.I)
ALIAS = {"единичку":1, "трешку":3, "трёшку":3, "сотню":100, "полтос":50,
         "трехсот":300, "трёхсот":300, "двухсот":200, "пятисот":500, "полляма":500000,
         "поллямa":500000,"мильён":1000000, "полторашка":1500, "тыс":1000}
WORD = re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape,ALIAS)) + r")(?!\w)", re.I)

@dataclass(frozen=True)
class Span:
    text: str
    a: int
    b: int
    num: str
    scale: str = ""
    currency: str = ""

    def __getitem__(self, k):
        return self.text[self.a:self.b] if k == 0 else getattr(self, k)

    def start(self):
        return self.a

    def end(self):
        return self.b

def extend(text, a, end, number, value, scale="", currency=""):
    if not currency:
        m = UNIT.match(text, end)
        if m["scale"] and (scale or re.match(r"\s*[.,]\s*к\b",m["scale"],re.I)):
            m = None
        if m and m.end()>end:
            if m["scale"]:
                scale=m["scale"].strip(" \t.,")
                value *= 1e6 if MILLIONS.match(scale) else 1e3
            currency=(m["currency"] or "").strip(" \t.")
            end=m.end()
    if re.search(r"(?:млн\.\s+руб|(?:млн|т|м)\.\s*р|т\.\s+руб)$", text[a:end], re.I) and text[end:end+1]==".":
        end += 1
    per = PER.match(text, end)
    if per:
        end=per.end()
    return Span(text,a,end,number,scale,currency),value

def money_candidates(text):
    blocked = [m.span() for m in core.service_marks.finditer(text)]
    selected=[]
    def add(pair):
        span, amount=pair
        a,b=span.start(),span.end()
        if any(a<hi and b>lo for lo,hi in blocked):
            return
        assert text[a:b]==span[0] and span[0].strip()==span[0]
        selected.append((span,amount))
        blocked.append((a,b))

    for m in COMPOUND.finditer(text):
        value=int(m[1])*10**6+int(re.sub(r"\D","",m[3]))
        add(extend(text,m.start(),m.end(),m[0],value,m[2]))
    for m in ODD.finditer(text):
        raw=m[0]
        # Обычный формат уже разбирается основным парсером.
        if not re.search(r"[:'’·оО]|[.,]\s|\s[.,]|\s{2,}",raw):
            continue
        norm=re.sub(r"\s+", "",raw.lower().replace("о","0"))
        chunks=re.split(r"[.,:'’·]",norm)
        if len(chunks)>1 and len(chunks[-1])<3:
            value=float("".join(chunks[:-1])+"."+chunks[-1])
        else:
            value=float("".join(chunks))
        add(extend(text,m.start(),m.end(),raw,value))
    for m,amount in core.message_options(text):
        raw=m[0]
        scale=(m["scale"] or "").strip()
        currency=(m["currency"] or "").strip()
        if m.re is core.digit_re and not scale and not currency and text[m.end():].startswith("."):
            # Цифры в записи «1.000.000» обрабатываются единым числом основным парсером.
            if re.match(r"\.\d",text[m.end():]):
                add((m,amount))
                continue
        add(extend(text,m.start(),m.end(),m["num"],amount,scale,currency))
    for m in WORD.finditer(text):
        if m[0].lower()=="тыс" and not core.word_hint.search(text[max(0,m.start()-22):m.end()+27]):
            continue
        add(extend(text,m.start(),m.end(),m[0],ALIAS[m[0].lower()]))
    return sorted(selected,key=lambda p:p[0].start())

def extract(messages):
    return [(i,span,value) for i,m in enumerate(messages) if not m["side"]
            for span,value in money_candidates(m["text"])]
