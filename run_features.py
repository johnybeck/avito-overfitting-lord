"""Цена торга. Обучение и прогноз для официального архива задания."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
from zipfile import ZipFile

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy import sparse
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import StratifiedKFold


GPU_PAUSE_MS = 0
COOL_AT = None
NEXT_TEMP_CHECK = 0.0


def temperature_c():
    import subprocess
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=True, timeout=10)
    return max(int(v.strip()) for v in result.stdout.splitlines() if v.strip())


def cool_if_needed():
    """По запросу приостанавливаем только обучение, без изменения настроек GPU."""
    import time
    global NEXT_TEMP_CHECK
    if COOL_AT is None or time.monotonic() < NEXT_TEMP_CHECK:
        return
    temp = temperature_c()
    if temp >= COOL_AT:
        print(f"Температура GPU {temp} °C, перерыв до {COOL_AT-7} °C", flush=True)
        deadline = time.monotonic() + 300
        while temp > COOL_AT - 7:
            if time.monotonic() >= deadline:
                raise RuntimeError("За пять минут температура не снизилась до заданной цели.")
            time.sleep(4)
            temp = temperature_c()
    NEXT_TEMP_CHECK = time.monotonic() + 2.0


def yield_gpu():
    if GPU_PAUSE_MS or COOL_AT is not None:
        import time
        import torch
        torch.cuda.synchronize()
        if GPU_PAUSE_MS:
            time.sleep(GPU_PAUSE_MS / 1000)
        cool_if_needed()


SEED = 42
verticals = ["Transport", "Goods", "Realty", "Services"]
names = dict(zip(verticals, ["Транспорт", "Товары", "Недвижимость", "Услуги"]))


def read_split(z, name):
    frame = pd.read_csv(z.open(name + ".csv"), dtype=str, keep_default_na=False)
    frame["messages"] = frame["payload"].map(json.loads)
    assert set(frame["vertical"]) == set(verticals)
    return frame


def conflicting(df, key):
    return df.groupby(key, sort=False)["target"].transform("nunique").gt(1)


def exact_f1(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    assert y.ndim == 1 and pred.shape == y.shape
    P, T = (pred != "NONE").sum(), (y != "NONE").sum()
    C = ((pred == y) & (y != "NONE")).sum()
    return float(2 * C / (P + T)) if P + T else 0.0

def evaluate(df, pred):
    pred = np.asarray(pred, dtype=object)
    assert len(pred) == len(df)
    scores = {}
    for v in verticals:
        mask = df["vertical"].eq(v).to_numpy()
        scores[names[v]] = exact_f1(df.loc[mask, "target"], pred[mask])
    scores["Macro-F1"] = np.mean(list(scores.values()))
    return pd.Series(scores)


def winners(n_chats, table, probabilities):
    # В каждом чате сохраняем один лучший текст и его оценку.
    ranked = table[["row", "price"]].assign(score=np.asarray(probabilities))
    best = ranked.sort_values("score", ascending=False, kind="stable").drop_duplicates("row")
    best = best.set_index("row").reindex(range(n_chats))
    best["price"] = best["price"].fillna("NONE")
    best["score"] = best["score"].fillna(-1.0)
    return best

def decide(best, threshold):
    return np.where(best["score"] >= threshold, best["price"], "NONE")


# Три части выражения — число, масштаб и валюта. Две последние необязательны.
number = r"(?P<num>\d{1,3}(?:[ .,\u00a0\u202f]\d{3}(?!\d))+(?:[.,]\d{1,2})?|\d+(?:[.,]\d+)?)"
scale = (r"(?P<scale>\s*(?:миллион(?:а|ов)?|млн|мил|мл|лям(?:а|ов)?|кк|тысяч[аиу]?|тыс|тыщ|[ткkmм])"
         r"(?=\W|$|руб|р\b))?")
currency = r"(?P<currency>(?:\.\s*|\s*)(?:руб(?:лей|ля|ль)?\b|р\b|[₽$€]))?"
price_re = re.compile(number + scale + currency, re.I)

def as_number(match):
    # Это приближение для сравнения. Валютные курсы и пропущенные единицы не учитываются.
    digits = re.sub(r"\s|[.,](?=\d{3}(?:\D|$))", "", match["num"]).replace(",", ".")
    unit = (match["scale"] or "").strip().lower()
    if unit.startswith(("м", "m", "лям", "кк")):
        return float(digits) * 1_000_000
    return float(digits) * (1_000 if unit else 1)


def find_options(messages):
    return [(i, m, as_number(m))
            for i, msg in enumerate(messages) if msg["side"] is False
            for m in price_re.finditer(msg["text"])]


def candidate_table(frame, extractor=find_options):
    rows = []
    for row_id, chat in enumerate(frame.itertuples(index=False)):
        messages = chat.messages
        found = extractor(messages)
        if not found:
            continue
        biggest = max(x[2] for x in found)
        for j, (i, match, value) in enumerate(found):
            text = messages[i]["text"]
            rows.append({
                "row": row_id, "category": chat.vertical,
                "price": match[0], "value": value, "number": match["num"],
                "unit": (match["scale"] or "").strip().lower(),
                "currency": (match["currency"] or "").strip().lower(),
                "left": text[:match.start()], "right": text[match.end():],
                "prev": messages[i - 1]["text"] if i else "",
                "next_msg": messages[i + 1]["text"] if i + 1 < len(messages) else "",
                "turn": i, "turns": len(messages), "order": j, "count": len(found),
                "is_max": value == biggest,
            })
    return pd.DataFrame(rows)

def candidate_labels(frame, table):
    truth = frame["target"].to_numpy()[table["row"].to_numpy()]
    return (table["price"].to_numpy() == truth).astype(int)


def normalize(s):
    s = re.sub(r"\d+", "#", s.lower().replace("ё", "е"))
    return " ".join(s.split())

def words(s):
    return re.findall(r"[а-яa-z]+|#|[?!%₽:$+/-]", s)

cues = {
    "offer": r"\b(забер|забра|возьм|купл|готов|предлаг|предлож|отда[дт]|продад|соглас)",
    "budget": r"\b(бюдж|макс|предел|рассчитыв|располага|улож|потолок|налич|на руках)",
    "discount": r"\b(скид|скин|уступ|сбро|сниж|доплат|обмен|торг)|%",
    "delivery": r"\b(достав|пересыл|привез|отправк|курьер)",
    "time": r"\b(час|минут|дней|сегодня в|завтра в|приед|подъед|начал[оа])|#\s*:\s*#",
    "measure": r"\b(штук|шт\b|размер|метр|см\b|мм\b|кг\b|км\b|кв\b|этаж|человек|ширин|высот)",
    "ask": r"\b(сколько|почем|стоимост|стоит|цен[ауые]|какая цена)",
}
cues = {name: re.compile(pattern) for name, pattern in cues.items()}


def price_features(r):
    digits = re.sub(r"\D", "", r.number)
    return {
        "category": r.category, "unit": r.unit, "currency": r.currency,
        "shape": normalize(r.price), "has_unit": bool(r.unit or r.currency),
        "digits": str(min(len(digits), 9)),
        "trailing_zeros": str(min(len(digits) - len(digits.rstrip("0")), 5)),
        "round": digits.endswith(("0", "5")), "small": r.value <= 10,
        "magnitude": str(int(np.log10(max(1, r.value)))),
        "log_value": np.log1p(r.value) / 10,
        "max": r.is_max, "only": r.count == 1, "first": r.order == 0,
        "last": r.order == r.count - 1, "count": np.log1p(r.count),
        "first_turn": r.turn == 0, "last_turn": r.turn == r.turns - 1,
        "turn_position": r.turn / max(r.turns - 1, 1),
        "turns": np.log1p(r.turns), "before": np.log1p(len(r.left)),
        "after": np.log1p(len(r.right)), "end_question": r.right.strip().startswith("?"),
        "joined": r.right[:1].isalpha() or r.left[-1:].isalpha(),
    }


def context_features(r):
    left, right = normalize(r.left), normalize(r.right)
    local = left[-45:] + " # " + right[:45]
    f = {}
    for cue, pat in cues.items():
        if pat.search(local):
            f["cue_" + cue] = True
            f[r.category + "_" + cue] = True
    for side, tokens in [("L", words(left)[::-1]), ("R", words(right))]:
        for j, token in enumerate(tokens[:6]):
            f[f"{side}_word_{token[:5]}"] = True
            if j < 2:
                f[f"{side}_{j}"] = token
        if tokens:
            f[f"{r.category}_{side}"] = tokens[0][:5]
    for side, text in [("prev", r.prev), ("next", r.next_msg)]:
        for token in words(normalize(text))[:10]:
            f[f"{side}_{token[:4]}"] = True
    return f


# Служебные метки заменяем пробелами той же длины, чтобы сохранить смещения.
service_marks = re.compile(r"<[a-z_]+(?:-[\d#_-]+)?>|\\u[0-9a-f]{4}", re.I)

def clean_text(text):
    return service_marks.sub(lambda m: " " * len(m[0]), text).lower().replace("ё", "е")

def has(pattern, text):
    return bool(re.search(pattern, text))

def near_number(r):
    left = clean_text(r.left).rstrip()
    right = clean_text(r.right).lstrip()
    l, s = left[-45:], right[:45]
    return {
        "за": has(r"\bза\s*$", l),
        "до": has(r"\b(?:до|не выше|не больше|не более|потолок|макс\w*)\W*$", l),
        "предел": has(r"\b(?:в (?:районе|пределах|идеале)|на сумму|около|хотя бы|примерно)\W*$", l),
        "покупка": has(r"(?:предло[жг]\w*|дам|даю|могу|готов\w*|бюджет\w*|хочу|есть|за)\W*$", l),
        "просьба": has(r"^(?:отда|отпуст|продад|уступ|забер|договор|рассмотр|можно|реальн|пойд|соглас|устро|интерес|возьм|купл|готов)", s),
        "скидка_слева": has(r"(?:скидк\w*|скин\w*|доплат\w*|достав\w*|пересыл\w*|торг)(?: на| в)?\W*$", l),
        "скидка_справа": has(r"^(?:скид|скин|доплат|достав|пересыл|сброс|уступите от)", s),
        "количество": has(r"^(?:шт|чел|метр|час|дн|день|минут|год|лет|см|мм|км|этаж|кв|комн|килограмм|кг|соток|м2|м²|процент|рублей скидк|%)", s),
        "время": has(r"\d\s*[:/]\s*$", l) or has(r"^\s*[:/]\s*\d", s),
        "нижняя": has(r"^\s*(?:[-–—]|до\b|или\b)\s*\d", s),
        "верхняя": has(r"\d\s*(?:[ткр₽]|тыс\w*|руб\w*|млн)?\s*(?:[-–—]|до|или)\s*$", l),
        "уточнение": has(r"(?:получается|т\.е\.|то есть|у вас|в объявлении|указано|почему|за что|входит)\b", l + " " + s),
        "чужая": has(r"\b(?:предлагали|предложили|предлагают|брал|покупал|покупала|нашел|нашла|продают|у других|в магазине)\b", l + " " + s),
        "дорого": has(r"\b(?:дороговато|дорого|много|перебор|не дам|не готов)\b", s[:22]),
        "модальность": has(r"\b(?:если|хотел\w*|хотим|могу|можно|давайте|готов\w*|мне бы|моя цена|мой бюджет)\b", l),
    }


def local_features(r):
    left = clean_text(r.left).rstrip()
    right = clean_text(r.right).lstrip()
    f = {"local_" + name: True for name, flag in near_number(r).items() if flag}
    ds = re.sub(r"\D", "", r.number)
    f.update({
        "n_digits": len(ds), "last_digit": ds[-1:] or "word",
        "zero_count": len(ds) - len(ds.rstrip("0")),
        "has_separators": has(r"[\s.,]", r.number),
        "price_only": not left and not right.strip(" \n!?.,"),
        "in_tag": has(r"(<[a-z_]+[-\d#]*|\\u[a-f0-9]{0,3})$", r.left.lower()),
        "prefix_char": r.left[-1:] if not r.left[-1:].isalnum() else "word",
        "suffix_char": r.right[:1] if not r.right[:1].isalnum() else "word",
        "question": "?" in right, "immediate_q": right.startswith("?"),
        "has_other_num": has(r"\d", left + " " + right),
        "numbers_before": len(re.findall(r"\d+", left)),
        "numbers_after": len(re.findall(r"\d+", right)),
        "value_log": np.log1p(r.value), "starts_year": 1950 <= r.value <= 2035,
        "as_words": not bool(ds), "tens": r.value % 10 == 0,
        "amount_short": not r.unit and not r.currency and r.value < 1000,
        "scaled": r.value / 1000 if r.value < 1_000_000 else r.value / 1_000_000,
    })
    for name, text in [("before", left), ("after", right)]:
        tokens = words(normalize(text))
        nearest = (tokens[::-1] if name == "before" else tokens)[:4]
        f[name + "_nwords"] = len(tokens)
        for k, token in enumerate(nearest):
            f[f"{name}_{k}_stem"] = token[:4]
        if len(nearest) >= 2:
            f[name + "_pair"] = " ".join(nearest[:2])
    return f


def dialogue_features(r, chat):
    before = chat[:r.turn]
    after = chat[r.turn + 1:]
    prev_s = next((m["text"] for m in reversed(before) if m["side"]), "")
    next_s = next((m["text"] for m in after if m["side"]), "")
    prev_b = next((m["text"] for m in reversed(before) if not m["side"]), "")
    next_b = next((m["text"] for m in after if not m["side"]), "")
    p, n = clean_text(prev_s), clean_text(next_s)
    f = {
        "seller_before": bool(before and before[-1]["side"]),
        "seller_after": bool(after and after[0]["side"]),
        "buyer_before": len(before) - sum(m["side"] for m in before),
        "buyer_after": len(after) - sum(m["side"] for m in after),
        "ask_budget": has(r"сколько|бюджет|какую цену|ваш\w* цен|почем|предлож|рассчитыв|за что|устроит", p),
        "ask_units": has(r"адрес|количеств|размер|человек|сколько штук|дат[ау]|возраст|метр|площадь|часов", p),
        "refusal": has(r"\bнет\b|дешев|мало|низк|смешн|неинтерес|не интерес|уступ|не готов|не смо|не могу|край|торг|откаж|не отдам", n),
        "reply_money": has(r"\d|[₽$]|цен[ыуам]|руб|тыс|деньг", n),
        "reply_accept": has(r"\b(да|ладно|давайте|ок|хорошо|договорились|согласен|забирайте)\b", n),
    }
    for key, text in [("seller_p", p), ("seller_n", n), ("buyer_p", clean_text(prev_b)), ("buyer_n", clean_text(next_b))]:
        f[key + "_len"] = len(text.strip())
        f[key + "_mention"] = r.price.lower() in text
        f[key + "_num"] = has(r"\d", text)
        for cue, pat in cues.items():
            if pat.search(text):
                f[key + "_" + cue] = True
    return f


def relative_features(r, chat, alternatives):
    # Сравниваем суммы и в буквальном масштабе, и с возможным пропуском «тысяч».
    v = max(r.value, 1)
    others = [(i, u) for i, u in alternatives if u > 0]
    amounts = [u for _, u in others]
    if not amounts:
        return {}
    f = {"dominance": v / max(amounts), "same_amount": amounts.count(v),
         "bigger": sum(u > v for u in amounts), "smaller": sum(u < v for u in amounts)}
    seller = [as_number(m) for msg in chat if msg["side"]
              for m in price_re.finditer(clean_text(msg["text"]))]
    for key, values in [
        ("prior", [u for i, u in others if i < r.turn]),
        ("later", [u for i, u in others if i > r.turn]),
        ("seller", seller),
    ]:
        ratios = [float(np.log10(u / v)) for u in values if u > 0]
        if ratios:
            # При записи «15» вместо «15000» логарифмы отличаются на три.
            closest = min((x - 3 * round(x / 3) for x in ratios), key=abs)
            f[key + "_ratio"] = closest
            f[key + "_equal"] = abs(closest) < 1e-6
            f[key + "_more"] = 0.001 < closest < 0.18
            f[key + "_less"] = -0.18 < closest < -0.001
            f[key + "_near"] = abs(closest) < 0.15
    return f


def feature_blocks(frame, table):
    groups = {}
    for r in table.itertuples(index=False):
        groups.setdefault(r.row, []).append((r.turn, r.value))

    local, dialogue, relative = [], [], []
    chats = frame["messages"].tolist()
    for r in table.itertuples(index=False):
        chat = chats[r.row]
        local.append(local_features(r))
        dialogue.append(dialogue_features(r, chat))
        relative.append(relative_features(r, chat, groups[r.row]))
    return local, dialogue, relative

def combine(*blocks):
    return [{k: v for row in rows for k, v in row.items()} for rows in zip(*blocks)]


extended_num = number.replace("{1,3}", "{1,4}")
extended_scale = scale.replace("тыщ", "тыщ[аиу]?|тысч|тсч|тис|тысячь").replace("миллион", "милл?ион")
extended_currency = currency.replace("р\\b", r"р\b|рэ\b|доллар(?:а|ов)?\b|евро\b")
dotted_end = r"(?:(?<=т\.р)\.|(?<=т\. р)\.)?"
digit_re = re.compile(extended_num + extended_scale + extended_currency + dotted_end, re.I)

# В «1 млн 200» последние три цифры могут означать тысячи.
large_unit = r"(?:миллион(?:а|ов)?|млн|мил|лям(?:а|ов)?|м)"
mixed_re = re.compile(
    r"(?<!\w)(?P<num>(?:(?P<head>\d+)\s*" + large_unit +
    r"|миллион|лям|мил)\.?\s*(?P<tail>\d{1,3})(?!\d))"
    r"(?P<scale>\s*(?:тысяч[аиу]?|тыс|[ткk])(?=\W|$|р\b))?" + extended_currency + dotted_end, re.I)
inverted_re = re.compile(
    r"(?<!\w)(?P<scale>тысяч|тыщ|тыс)\s+(?:за\s+)?(?P<num>\d+)(?!\d)" + extended_currency, re.I)

def mixed_value(m):
    return int(m["head"] or 1) * 1_000_000 + int(m["tail"]) * 1_000


small = "ноль один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать тринадцать четырнадцать пятнадцать шестнадцать семнадцать восемнадцать девятнадцать".split()
tens = "двадцать тридцать сорок пятьдесят шестьдесят семьдесят восемьдесят девяносто".split()
hundreds = "сто двести триста четыреста пятьсот шестьсот семьсот восемьсот девятьсот".split()
lexicon = {word: i for i, word in enumerate(small)}
lexicon.update({word: 10 * i for i, word in enumerate(tens, 2)})
lexicon.update({word: 100 * i for i, word in enumerate(hundreds, 1)})
lexicon.update({
    "одна": 1, "одну": 1, "две": 2, "полтора": 1.5, "полторы": 1.5, "пару": 2,
    "десятку": 10, "сотку": 100, "полтинник": 50, "пятерку": 5, "пятёрку": 5,
    "тысяча": 1000, "тысячу": 1000, "тысячи": 1000, "тысяч": 1000,
    "тыща": 1000, "тыщу": 1000, "тыщи": 1000, "тыщ": 1000,
    "миллион": 10**6, "миллиона": 10**6, "миллионов": 10**6, "полмиллиона": 500_000,
    "мильон": 10**6, "милион": 10**6, "лям": 10**6, "ляма": 10**6, "лямов": 10**6,
    "лимон": 10**6, "лямон": 10**6,
})
one_token = "(?:" + "|".join(sorted(lexicon, key=len, reverse=True)) + ")"
word_re = re.compile(
    r"(?<!\w)(?P<num>" + one_token + r"(?:\s+" + one_token + r"){0,6})"
    r"(?P<scale>\s+(?:млн|тыс|[ткk]))?" + extended_currency + r"(?!\w)", re.I)
word_hint = re.compile(r"\b(?:за|до|дам|даю|могу|готов\w*|отда\w*|продад\w*|забер\w*|возьм\w*|купл\w*|бюджет\w*|максимум|цен[ау]|налич\w*|предлож\w*)\b", re.I)

def word_value(m):
    total, group = 0, 0
    for token in m["num"].lower().split():
        u = lexicon[token]
        if u in (1000, 1_000_000):
            total += (group or 1) * u
            group = 0
        else:
            group += u
    if total >= 1_000_000 and 0 < group < 1000:
        group *= 1000
    unit = (m["scale"] or "").strip().lower()
    return (total + group) * (1_000_000 if unit == "млн" else 1000 if unit else 1)


def message_options(text):
    # В приоритете более полная запись. Массив занятых интервалов хранит позиции в исходной строке.
    occupied = [m.span() for m in service_marks.finditer(text)]
    result = []
    for pattern, convert in [(mixed_re, mixed_value), (inverted_re, as_number),
                             (digit_re, as_number), (word_re, word_value)]:
        for m in pattern.finditer(text):
            start, end = m.span()
            if any(start < b and end > a for a, b in occupied):
                continue
            value = convert(m)
            if pattern is word_re:
                window = text[max(0, start - 32):end + 32]
                simple = not m["scale"] and not m["currency"]
                if simple and value < 20 and not word_hint.search(window) and text.strip(" ?!.") != m[0]:
                    continue
                if m[0].lower() in {"тыщ", "тысяч", "ляма", "миллиона", "миллионов"}:
                    continue
            occupied.append((start, end))
            result.append((m, value))
    return sorted(result, key=lambda x: x[0].start())

def find_extended(messages):
    return [(i, m, value)
            for i, msg in enumerate(messages) if not msg["side"]
            for m, value in message_options(msg["text"])]


def is_non_offer(r):
    # Отсекаем узкие случаи, где сумма явно относится к другой сущности.
    a = re.split(r"[.!?;\n\d]", clean_text(r.left)[-100:])[-1].strip()
    b = re.split(r"[.!?;\n\d]", clean_text(r.right)[:90])[0].strip()
    explicit = has(r"^(?:за все\s+)?(?:заберу|куплю|беру|возьму|готов\w*|предлагаю|могу отдать|соглас\w*|отдадите)\b", b)
    if explicit:
        return False
    if has(r"^\s*(?:%|процент(?:а|ов)?\b)", b):
        return True
    if has(r"\b(?:скидк[аиуеой]+|скидос)(?:\s+(?:в размере|на|хотя бы|в|еще|примерно))?\W*$", a):
        return True
    if has(r"\b(?:доставка|доставку|пересылка|пересылку|за доставку)\s*(?:стоит|будет|обойдется|выйдет|вышла|еще|за|в|около)?\W*$", a):
        return True
    if has(r"\b(?:нашел|нашла|нашли|видел[аи]?|предлагают|продают)\b.{0,30}\bза\s*$", a) and has(r"\b(?:в другом магазине|в другом месте|у конкурентов|у других)\b", b):
        return True
    return False

def enforce_rules(table, scores):
    excluded = np.fromiter((is_non_offer(r) for r in table.itertuples(index=False)), dtype=bool)
    return np.where(excluded, 0.0, scores)


def all_features(frame, table):
    return combine(base_features(table), *feature_blocks(frame, table))


def base_features(table):
    return [{**price_features(r), **context_features(r)} for r in table.itertuples(index=False)]

def fit_tree(rows, y):
    dv = DictVectorizer()
    matrix = dv.fit_transform(rows)
    keep = np.asarray((matrix != 0).sum(axis=0)).ravel() >= 10
    tree = LGBMClassifier(
        n_estimators=300, learning_rate=0.07, num_leaves=31, min_child_samples=20,
        reg_lambda=2, colsample_bytree=0.8, random_state=SEED, n_jobs=2,
        verbosity=-1, deterministic=True, force_col_wise=True,
    )
    tree.fit(matrix[:, keep], y)
    return dv, keep, tree

def predict_tree(model, rows):
    dv, keep, tree = model
    return tree.booster_.predict(dv.transform(rows)[:, keep], num_threads=2)


def text_matrix(frame, table):
    """Фиксированные хеши фрагментов текста. Здесь нет обучения и обращения к target."""
    local, summary, hints = [], [], []
    for r in table.itertuples(index=False):
        left = normalize(clean_text(r.left))
        right = normalize(clean_text(r.right))
        prev = normalize(clean_text(r.prev))
        after = normalize(clean_text(r.next_msg))
        l, h = left[-55:], right[:55]
        local.append("^"*(len(left)<=55) + l + " @ " + h + "$"*(len(right)<=55))
        parts = []
        for prefix, snippet in [("l", l), ("r", h), ("p", prev[-68:]), ("n", after[:68])]:
            tok = words(snippet)
            tok = tok[::-1] if prefix in ("l","p") else tok
            for i, t in enumerate(tok[:9]):
                parts.append(prefix + t[:5])
                if i < 2:
                    parts.append(f"{prefix}{i}_{t[:5]}")
        summary.append(" ".join(parts))
        order = int(np.log10(max(1, r.value)))
        kind = re.sub(r"\s+", "_", normalize(r.unit + r.currency)) or "plain"
        hints.append(" ".join([r.category, "mag"+str(order), "unit_"+kind, "max"+str(r.is_max),
                               "solo"+str(r.count==1), "level"+r.category+str(order),
                               "question"+str(right.startswith("?")), "first"+str(r.turn==0),
                               "nl"+str(not left), "nr"+str(not right), "aligned"+str(r.turns<=3)]))
    cfg = dict(alternate_sign=False, binary=True, lowercase=False, dtype=np.float32)
    chars = HashingVectorizer(analyzer="char", ngram_range=(3,5), n_features=2**18, **cfg)
    tokens = HashingVectorizer(tokenizer=str.split, token_pattern=None, n_features=2**16, **cfg)
    flags = HashingVectorizer(tokenizer=str.split, token_pattern=None, n_features=2**12, **cfg)
    return sparse.hstack([chars.transform(local), tokens.transform(summary)*0.8,
                          flags.transform(hints)*0.55], format="csr")

def learn_text(matrix, y):
    model = SGDClassifier(loss="log_loss", random_state=SEED, alpha=2e-5, average=True,
                          max_iter=60, tol=0.0002)
    return model.fit(matrix, y)


def competitor_features(table, logits):
    view = table[["row", "price", "value"]].assign(z=logits)
    unique = view.sort_values("z", ascending=False, kind="stable").drop_duplicates(["row", "price"])
    first = unique.drop_duplicates("row").set_index("row")
    second = unique[unique.duplicated("row")].drop_duplicates("row").set_index("row")
    best = view["row"].map(first["z"])
    other = best.where(view["price"] != view["row"].map(first["price"]), view["row"].map(second["z"])).fillna(-12)
    return [{"text_score": float(z), "top_other": float(v), "text_gap": float(z-v),
             "text_max": float(h), "text_leader": bool(z==h)}
            for z, v, h in zip(logits, other, best)]


def apply_thresholds(frame, table, probabilities, thresholds):
    thresholds_by_row = frame["vertical"].map(thresholds).to_numpy()
    assert np.isfinite(thresholds_by_row).all()
    return decide(winners(len(frame), table, probabilities), thresholds_by_row)


def fit_cpu(table, rows, y, matrix, text_oof):
    features = combine(rows, competitor_features(table, text_oof))
    return learn_text(matrix, y), fit_tree(features, y)

def predict_cpu(model, frame, table):
    text_model, tree = model
    z = text_model.decision_function(text_matrix(frame, table))
    features = combine(all_features(frame, table), competitor_features(table, z))
    return predict_tree(tree, features)


GPU_CUTS = {"Transport": 0.35, "Goods": 0.40, "Realty": 0.50, "Services": 0.40}
CPU_CUTS = {"Transport": 0.50, "Goods": 0.45, "Realty": 0.50, "Services": 0.20}

def mix_final(joint, neural):
    return 0.75 * joint + 0.25 * neural


os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

def reproducible_gpu():
    import torch
    import warnings
    # При локальном запуске без виджетов работают обычные текстовые индикаторы.
    warnings.filterwarnings("ignore", message=r"IProgress not found\. Please update jupyter and ipywidgets.*")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def gpu_available():
    from importlib.util import find_spec
    if find_spec("torch") is None or find_spec("transformers") is None:
        return False
    import torch
    return torch.cuda.is_available()

def prepare_gpu():
    reproducible_gpu()
    import torch
    from transformers import AutoTokenizer
    device = torch.device("cuda")
    source, options = model_source()
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    return tokenizer, device


MODEL_ID = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
MAX_TOKENS = 160
BATCH_SIZE = 96
N_EPOCHS = 4

def model_source():
    local = Path(os.environ.get("AVITO_RUBERT", "rubert_tiny2"))
    if (local / "model.safetensors").exists():
        return str(local), {"local_files_only": True}
    return MODEL_ID, {"revision": REVISION}

def compact(text):
    text = service_marks.sub(" ", text)
    text = re.sub(r"\[(?:MASK|SEP|CLS|UNK|PAD)\]", " ", text, flags=re.I)
    return " ".join(text.split())

def marked_context(r, chat):
    # Сам фрагмент ставим в первую часть, чтобы он сохранился при обрезке длинного контекста.
    a = compact(r.left)[-108:]
    b = compact(r.right)[:108]
    center = f"{names[r.category]}. Покупатель — {a} [MASK] {r.price} [MASK] {b}"
    neighbors = []
    for gap in (1, -1, 2, -2):
        j = r.turn + gap
        if not 0 <= j < len(chat):
            continue
        msg = chat[j]
        body = compact(msg["text"])
        if not body:
            continue
        author = "продавец" if msg["side"] else "покупатель"
        moment = "после" if gap > 0 else "ранее"
        short = body[:110] if gap > 0 else body[-110:]
        neighbors.append(f"{moment} {author} — {short}")
    return center + " [SEP] " + " [SEP] ".join(neighbors)

def numeric_context(r):
    # Признаки фиксированы и не используют разметку других строк.
    d = re.sub(r"\D", "", r.number)
    return [
        np.log1p(r.value) / 15, min(len(d), 9) / 9,
        (len(d) - len(d.rstrip("0"))) / 6, d.endswith(("0", "5")),
        bool(r.unit), bool(r.currency), not d, r.is_max,
        r.count == 1, r.order == 0, r.order == r.count - 1, min(r.count, 10) / 10,
        r.turn == 0, r.turn == r.turns - 1, r.turn / max(r.turns - 1, 1),
        not r.left.strip(), not r.right.strip(), r.right.strip().startswith("?"),
        *[r.category == v for v in verticals],
    ]


def encode_candidates(frame, table, tokenizer, device):
    import torch
    chats = frame["messages"].tolist()
    texts, side_features = [], []
    for r in table.itertuples(index=False):
        texts.append(marked_context(r, chats[r.row]))
        side_features.append(numeric_context(r))
    enc = tokenizer(texts, padding="max_length", max_length=MAX_TOKENS, truncation=True,
                    return_attention_mask=False, return_token_type_ids=False, return_tensors="np")
    ids = enc["input_ids"]
    assert np.all((ids == tokenizer.mask_token_id).sum(axis=1) >= 1)
    focus = np.argmax(ids == tokenizer.mask_token_id, axis=1)
    lengths = (ids != tokenizer.pad_token_id).sum(axis=1)
    return {
        "ids": torch.as_tensor(ids, dtype=torch.long, device=device),
        "focus": torch.as_tensor(focus, dtype=torch.long, device=device),
        "num": torch.as_tensor(np.asarray(side_features, dtype=np.float32), device=device),
        "lengths": lengths, "pad": tokenizer.pad_token_id,
    }

def batches(indices, lengths, batch_size, rng=None):
    # Близкие по длине примеры в одном батче экономят память. При обучении мешаем батчи.
    order = np.asarray(indices)
    if rng is not None:
        order = rng.permutation(order)
    groups = (lengths[order] + 31) // 32
    order = order[np.argsort(groups, kind="stable")]
    parts = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
    if rng is not None:
        rng.shuffle(parts)
    for ids in parts:
        width = min(MAX_TOKENS, ((int(lengths[ids].max()) + 7) // 8) * 8)
        yield ids, width


def new_network(n_numeric, device, seed):
    import torch
    from torch import nn
    from transformers import AutoModel
    torch.manual_seed(seed)
    source, options = model_source()

    class PriceClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(
                source, **options, use_safetensors=True, add_pooling_layer=False,
                attn_implementation="eager")
            hidden = self.encoder.config.hidden_size
            self.norm = nn.LayerNorm(2 * hidden)
            self.classifier = nn.Sequential(
                nn.Dropout(0.15), nn.Linear(2 * hidden + n_numeric, 128),
                nn.GELU(), nn.Dropout(0.10), nn.Linear(128, 1),
            )

        def forward(self, data, idx, width):
            ids = data["ids"][idx, :width]
            hidden = self.encoder(input_ids=ids, attention_mask=ids.ne(data["pad"])).last_hidden_state
            mark = data["focus"][idx]
            target = hidden[torch.arange(ids.size(0), device=ids.device), mark]
            representation = self.norm(torch.cat([hidden[:, 0], target], dim=1))
            inp = torch.cat([representation, data["num"][idx]], dim=1)
            return self.classifier(inp).squeeze(1).float()

    return PriceClassifier().to(device)

def forward_scores(model, data, indices, device):
    import torch
    model.eval()
    out = torch.empty(len(data["lengths"]), dtype=torch.float32, device=device)
    with torch.inference_mode():
        for rows, width in batches(indices, data["lengths"], BATCH_SIZE * 2):
            idx = torch.as_tensor(rows, device=device, dtype=torch.long)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                out[idx] = model(data, idx, width).sigmoid()
            yield_gpu()
    return out[torch.as_tensor(indices, dtype=torch.long, device=device)].cpu().numpy()


def fine_tune(data, y, train_ids, predict_sets, seed, device, epochs=N_EPOCHS):
    import torch
    import time
    from transformers import get_linear_schedule_with_warmup
    rng = np.random.default_rng(seed)
    model = new_network(data["num"].shape[1], device, seed)
    head = list(model.norm.parameters()) + list(model.classifier.parameters())
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": 5e-5},
        {"params": head, "lr": 6e-4},
    ], weight_decay=0.01, fused=True)
    total = int(np.ceil(len(train_ids) / BATCH_SIZE)) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1, int(0.08 * total)), total)
    labels = torch.as_tensor(y, dtype=torch.float32, device=device)
    results = {name: [] for name in predict_sets}
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for epoch in range(epochs):
        start = time.monotonic()
        model.train()
        running = torch.zeros((), device=device)
        for rows, width in batches(train_ids, data["lengths"], BATCH_SIZE, rng):
            idx = torch.as_tensor(rows, device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                scores = model(data, idx, width)
                loss = loss_fn(scores, labels[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            yield_gpu()
            running += loss.detach() * len(rows)
        for name, (part, ids) in predict_sets.items():
            results[name].append(forward_scores(model, part, ids, device))
        avg = float(running.item()) / len(train_ids)
        assert np.isfinite(avg)
        print(f"Эпоха {epoch + 1} · loss {avg:.4f} · {time.monotonic()-start:.1f} с", flush=True)
    return {name: np.stack(values) for name, values in results.items()}

def rubert_oof(data, y, fold_id, device, on_fold=None):
    import torch
    scores = np.full((N_EPOCHS, len(y)), np.nan, dtype=np.float32)
    for k in range(int(fold_id.max()) + 1):
        a, b = np.flatnonzero(fold_id != k), np.flatnonzero(fold_id == k)
        print(f"Часть {k + 1}/{int(fold_id.max()) + 1}. Обучение {len(a)}, проверка {len(b)}", flush=True)
        predictions = fine_tune(data, y, a, {"oof": (data, b)}, SEED + k, device)
        scores[:, b] = predictions["oof"]
        if on_fold is not None:
            on_fold(k, scores)
        torch.cuda.empty_cache()
    assert np.isfinite(scores).all()
    return scores


BASE_ID = "DeepPavlov/rubert-base-cased"
BASE_REF = "4036cab694767a299f2b9e6492909664d9414229"
BASE_SHA = "e5691c9cb13c98d396ae2e584f4d01a098fc9416a882425ece4359b807730890"
BASE_BATCH = 48
BASE_EPOCHS = 3

def base_source():
    folder = Path(os.environ.get("AVITO_RUBERT_BASE", "rubert_base"))
    if not (folder / "pytorch_model.bin").exists():
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(BASE_ID, revision=BASE_REF,
                      allow_patterns=["config.json", "special_tokens_map.json", "tokenizer_config.json",
                                      "vocab.txt", "pytorch_model.bin"]))
    with (folder / "pytorch_model.bin").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != BASE_SHA:
            raise ValueError("Неверная контрольная сумма RuBERT-base")
    return str(folder)


def new_base_network(source, n_numeric, device, seed):
    import torch
    from torch import nn
    from transformers import AutoModel
    torch.manual_seed(seed)

    class LargeBidModel(nn.Module):
        def __init__(self):
            super().__init__()
            from transformers.utils import logging as transformer_log
            level = transformer_log.get_verbosity()
            try:
                # У старого чекпоинта есть головы предобучения. Проверяем ниже,
                # что пропущены только они и неиспользуемый пулер.
                transformer_log.set_verbosity_error()
                self.encoder, info = AutoModel.from_pretrained(
                    source, local_files_only=True, trust_remote_code=False, weights_only=True,
                    use_safetensors=False, add_pooling_layer=False, output_loading_info=True,
                    attn_implementation="eager")
            finally:
                transformer_log.set_verbosity(level)
            assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
            assert all(key.startswith(("pooler.", "cls.")) for key in info["unexpected_keys"])
            self.encoder.embeddings.requires_grad_(False)
            for layer in self.encoder.encoder.layer[:6]:
                layer.requires_grad_(False)
            hidden = self.encoder.config.hidden_size
            self.norm = nn.LayerNorm(2 * hidden)
            self.classifier = nn.Sequential(
                nn.Dropout(.15), nn.Linear(2 * hidden + n_numeric, 192),
                nn.GELU(), nn.Dropout(.1), nn.Linear(192, 1),
            )

        def freeze_dropout(self):
            self.encoder.embeddings.eval()
            for layer in self.encoder.encoder.layer[:6]:
                layer.eval()

        def forward(self, data, idx, width):
            ids = data["ids"][idx,:width]
            hidden = self.encoder(input_ids=ids, attention_mask=ids.ne(data["pad"])).last_hidden_state
            pos = data["focus"][idx]
            target = hidden[torch.arange(ids.size(0), device=ids.device), pos]
            h = self.norm(torch.cat([hidden[:,0], target], dim=1))
            inp = torch.cat([h, 3 * data["num"][idx]], dim=1)
            return self.classifier(inp).squeeze(1).float()

    return LargeBidModel().to(device)


def fit_base(source, data, y, train_ids, predict_sets, seed, device, epochs=BASE_EPOCHS):
    import torch
    import time
    from transformers import get_linear_schedule_with_warmup
    rng = np.random.default_rng(seed)
    model = new_base_network(source, data["num"].shape[1], device, seed)
    head = list(model.norm.parameters()) + list(model.classifier.parameters())
    learnable = [p for p in model.encoder.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([
        {"params": learnable, "lr": 2.5e-5},
        {"params": head, "lr": 3e-4},
    ], weight_decay=0.01, fused=True)
    total = int(np.ceil(len(train_ids) / BASE_BATCH)) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, max(1,int(.08*total)), total)
    targets = torch.as_tensor(y, dtype=torch.float32, device=device)
    results = {name: [] for name in predict_sets}
    loss_fn = torch.nn.BCEWithLogitsLoss()
    for epoch in range(epochs):
        start = time.monotonic()
        model.train()
        model.freeze_dropout()
        running = torch.zeros((),device=device)
        for rows,width in batches(train_ids, data["lengths"], BASE_BATCH, rng):
            idx = torch.as_tensor(rows, device=device, dtype=torch.long)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported()):
                loss = loss_fn(model(data, idx, width), targets[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            yield_gpu()
            running += loss.detach() * len(rows)
        model.eval()
        for name, (part,ids) in predict_sets.items():
            output = torch.empty(len(part["lengths"]), dtype=torch.float32, device=device)
            with torch.inference_mode():
                for rows,width in batches(ids,part["lengths"], BASE_BATCH*2):
                    idx=torch.as_tensor(rows,device=device,dtype=torch.long)
                    with torch.autocast("cuda",dtype=torch.bfloat16,enabled=torch.cuda.is_bf16_supported()):
                        output[idx] = model(part,idx,width).sigmoid()
                    yield_gpu()
            results[name].append(output[torch.as_tensor(ids,device=device)].cpu().numpy())
        print(f"Эпоха {epoch + 1} · loss {running.item()/len(train_ids):.4f} · {time.monotonic()-start:.1f} с", flush=True)
    return {key:np.stack(value) for key,value in results.items()}


BASE_CUTS = {"Transport": 0.40, "Goods": 0.40, "Realty": 0.45, "Services": 0.30}

def base_tokenizer():
    from transformers import BertTokenizer
    source = base_source()
    return source, BertTokenizer.from_pretrained(source, local_files_only=True)

def base_for_splits(source, encoder, data, y, splits, device):
    sets = {}
    for key, (frame, table) in splits.items():
        encoded = encode_candidates(frame, table, encoder, device)
        sets[key] = (encoded, np.arange(len(table)))
    result = fit_base(source, data, y, np.arange(len(y)), sets, SEED+100, device)
    return {key: scores[-1] for key, scores in result.items()}


def neural_features(table, probability):
    proba = np.clip(np.asarray(probability, dtype=float), 1e-6, 1-1e-6)
    logit = np.log(proba / (1 - proba))
    scores = competitor_features(table, logit)
    return [{"bert_" + key: val for key, val in row.items()} for row in scores]


def fit_joint(table, rows, y, z, p_bert):
    return fit_tree(combine(rows, competitor_features(table, z), neural_features(table, p_bert)), y)

def predict_joint(linear_model, tree, frame, table, p_bert):
    z = linear_model.decision_function(text_matrix(frame, table))
    features = combine(all_features(frame, table), competitor_features(table, z),
                       neural_features(table, p_bert))
    return predict_tree(tree, features)

def full_gpu_predictions(train_data, y, splits, tokenizer, device):
    sets = {}
    for key, (frame, table) in splits.items():
        encoded = encode_candidates(frame, table, tokenizer, device)
        sets[key] = (encoded, np.arange(len(table)))
    result = fine_tune(train_data, y, np.arange(len(y)), sets, SEED, device)
    return {key: scores[-1] for key, scores in result.items()}


def export_answer(frame, pred, output_file):
    pred = np.asarray(pred, dtype=object)
    assert pred.shape == (len(frame),)
    assert frame["chat_id"].is_unique and frame["chat_id"].str.len().gt(0).all()
    assert all(isinstance(s, str) and s.strip() and s == s.strip() for s in pred)
    for chat, price in zip(frame["messages"], pred):
        if price != "NONE":
            assert any(not msg["side"] and price in msg["text"] for msg in chat)
    result = pd.DataFrame({"chat_id": frame["chat_id"].astype(str).to_numpy(), "target_price": pred})
    out = Path(output_file)
    out.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out, index=False, encoding="utf-8", lineterminator="\n")
    check = pd.read_csv(out, dtype=str, keep_default_na=False, encoding="utf-8")
    assert list(check) == ["chat_id", "target_price"]
    assert check["chat_id"].is_unique and check.equals(result)
    print(out.name, "· строк", len(check), "· с ценой", int((pred != "NONE").sum()))
    print("SHA-256", hashlib.sha256(out.read_bytes()).hexdigest())
    return result


def load_data(archive):
    with ZipFile(archive) as z:
        train_raw, val, test = (read_split(z, part) for part in ["train", "val", "test"])
    controversial = conflicting(train_raw, "chat_id") | conflicting(train_raw, "payload")
    overlap = train_raw["payload"].isin(val["payload"])
    train = train_raw.loc[~controversial & ~overlap].drop_duplicates("payload").reset_index(drop=True)
    assert train["payload"].is_unique and train["chat_id"].is_unique
    assert val["chat_id"].is_unique and test["chat_id"].is_unique and "target" not in test
    assert not set(train["payload"]) & set(val["payload"])
    assert not set(train["chat_id"]) & set(val["chat_id"])
    return train, val, test


def candidate_folds(train, table):
    strata = train["vertical"] + train["target"].eq("NONE").astype(str)
    splitter = StratifiedKFold(n_splits=4, shuffle=True, random_state=SEED)
    by_chat = np.full(len(train), -1, dtype=int)
    for k, (_, ids) in enumerate(splitter.split(train, strata)):
        by_chat[ids] = k
    assert np.all(by_chat >= 0)
    return by_chat[table["row"].to_numpy()]


def text_oof(matrix, y, fold_id):
    logits = np.full(len(y), np.nan)
    for k in np.unique(fold_id):
        b = fold_id == k
        model = learn_text(matrix[~b], y[~b])
        logits[b] = model.decision_function(matrix[b])
    assert np.isfinite(logits).all()
    return logits


def paired_delta(frame, reference, new, iterations=4000):
    """В каждой категории повторно выбираем те же номера диалогов для обеих моделей."""
    rng = np.random.default_rng(SEED)
    deltas = []
    for v in verticals:
        mask = frame["vertical"].eq(v).to_numpy()
        y = frame.loc[mask, "target"].to_numpy()
        a, b = np.asarray(reference)[mask], np.asarray(new)[mask]
        correct_a = (a == y) & (a != "NONE")
        correct_b = (b == y) & (b != "NONE")
        events = np.stack([correct_a, a != "NONE", correct_b, b != "NONE", y != "NONE"], axis=1)
        # Диалоги с одинаковым набором индикаторов вносят один и тот же вклад в F1.
        kinds, freq = np.unique(events, axis=0, return_counts=True)
        sampled = rng.multinomial(len(y), freq / len(y), size=iterations) @ kinds.astype(int)
        ca, pa, cb, pb, total = sampled.T
        deltas.append(2 * cb / np.maximum(pb + total, 1) - 2 * ca / np.maximum(pa + total, 1))
    by_category = np.column_stack(deltas)
    joint = np.column_stack([by_category, by_category.mean(axis=1)])
    interval = pd.DataFrame(np.quantile(joint, [.025, .975], axis=0).T,
                            columns=["2,5%", "97,5%"], index=list(names.values()) + ["Macro-F1"])
    interval.insert(0, "Изменение", evaluate(frame, new) - evaluate(frame, reference))
    return interval


def solve(train, val, test, mode, compare_cpu=False):
    table = candidate_table(train, find_extended)
    labels = candidate_labels(train, table)
    fold_id = candidate_folds(train, table)
    print("Кандидатов для обучения", len(table), flush=True)
    inputs = text_matrix(train, table)
    z = text_oof(inputs, labels, fold_id)
    features = all_features(train, table)
    parts = {k: (df, candidate_table(df, find_extended)) for k, df in [("val", val), ("test", test)]}
    scores = {}
    if mode == "cpu":
        cuts = CPU_CUTS
        model = fit_cpu(table, features, labels, inputs, z)
        for key, (frame, candidates) in parts.items():
            scores[key] = predict_cpu(model, frame, candidates)
    else:
        import torch
        cuts = GPU_CUTS
        tokenizer, device = prepare_gpu()
        print("Устройство", torch.cuda.get_device_name(device), flush=True)
        data = encode_candidates(train, table, tokenizer, device)
        # Для финального обучения нужны только внешние прогнозы первого уровня.
        # Шесть дополнительных пар в ноутбуке нужны для оценки качества самого стека.
        outer = rubert_oof(data, labels, fold_id, device)
        model = fit_joint(table, features, labels, z, outer[-1])
        linear = learn_text(inputs, labels)
        neural = full_gpu_predictions(data, labels, parts, tokenizer, device)
        if mode == "base":
            cuts = BASE_CUTS
            source, encoder = base_tokenizer()
            base_data = encode_candidates(train, table, encoder, device)
            larger = base_for_splits(source, encoder, base_data, labels, parts, device)
        for key, (frame, candidates) in parts.items():
            joint = predict_joint(linear, model, frame, candidates, neural[key])
            scores[key] = mix_final(joint, larger[key] if mode == "base" else neural[key])
    predictions = {key: apply_thresholds(df, candidates, enforce_rules(candidates, scores[key]), cuts)
                   for key, (df, candidates) in parts.items()}
    if compare_cpu and mode != "cpu":
        cpu = fit_cpu(table, features, labels, inputs, z)
        candidates = parts["val"][1]
        raw = predict_cpu(cpu, val, candidates)
        reference = apply_thresholds(val, candidates, enforce_rules(candidates, raw), CPU_CUTS)
        print("Разница с CPU на val и парный бутстрэп-интервал")
        print(paired_delta(val, reference, predictions["val"]).round(6).to_string())
        print("Число ошибок CPU и выбранного варианта",
              int((reference != val["target"].to_numpy()).sum()),
              int((predictions["val"] != val["target"].to_numpy()).sum()))
    return predictions


def main():
    parser = argparse.ArgumentParser(description="Извлечение предложенной цены из диалогов")
    parser.add_argument("--data", type=Path, required=True, help="Оригинальный ZIP с тремя CSV")
    parser.add_argument("--output", type=Path, help="Файл результата в UTF-8")
    parser.add_argument("--mode", choices=["cpu", "gpu", "base"], default="cpu")
    parser.add_argument("--compare-cpu", action="store_true", help="На val сравнить нейросетевое решение с CPU")
    parser.add_argument("--weights", type=Path, help="Каталог с локальными весами и токенизатором RuBERT-tiny2")
    parser.add_argument("--base-weights", type=Path, help="Каталог с локальными весами и токенизатором RuBERT-base")
    parser.add_argument("--pause-ms", type=int, default=0, help="Пауза между батчами на GPU, миллисекунды")
    parser.add_argument("--cool-at", type=int, help="Приостановить обучение при указанной температуре GPU в °C. Нужна nvidia-smi")
    args = parser.parse_args()
    if args.pause_ms < 0:
        parser.error("--pause-ms должен быть неотрицательным")
    global GPU_PAUSE_MS, COOL_AT
    GPU_PAUSE_MS = args.pause_ms
    if args.cool_at is not None and args.mode != "cpu":
        if args.cool_at <= 7:
            parser.error("--cool-at должен быть больше 7")
        COOL_AT = args.cool_at
        cool_if_needed()
    if not args.data.is_file():
        parser.error("Укажите существующий ZIP через --data")
    filenames = {"gpu": "answer_features.csv", "cpu": "answer_features_cpu.csv", "base": "answer_features_base.csv"}
    out = args.output or Path(filenames[args.mode])
    if out.resolve() == args.data.resolve() or out.suffix.lower() != ".csv":
        parser.error("--output должен указывать на отдельный файл CSV")
    if args.weights is not None:
        if not (args.weights / "model.safetensors").is_file():
            parser.error("В каталоге --weights нет model.safetensors")
        os.environ["AVITO_RUBERT"] = str(args.weights.resolve())
    if args.base_weights is not None:
        if not (args.base_weights / "pytorch_model.bin").is_file():
            parser.error("В каталоге --base-weights нет pytorch_model.bin")
        os.environ["AVITO_RUBERT_BASE"] = str(args.base_weights.resolve())
    if args.mode != "cpu" and not gpu_available():
        parser.error("Для нейросетей установите CUDA-версию torch и transformers. Либо выберите --mode cpu.")
    print("SHA-256 архива", hashlib.sha256(args.data.read_bytes()).hexdigest())
    train, val, test = load_data(args.data)
    print("Размеры train / val / test", len(train), len(val), len(test))
    assert len(test) == 3349, "Проверьте версию исходного набора данных"
    pred = solve(train, val, test, args.mode, compare_cpu=args.compare_cpu)
    print("Результат на val")
    print(evaluate(val, pred["val"]).round(6).to_string())
    export_answer(test, pred["test"], out)


if __name__ == "__main__":
    main()
