"""Product attributes that help distinguish similar titles within one search."""

import re
from functools import lru_cache

import numpy as np
import pandas as pd

ALIASES = {
    "айфон": "iphone",
    "айфона": "iphone",
    "айпад": "ipad",
    "макбук": "macbook",
    "эппл": "apple",
    "самсунг": "samsung",
    "сяоми": "xiaomi",
    "ксиаоми": "xiaomi",
    "редми": "redmi",
    "хуавей": "huawei",
    "хонор": "honor",
    "сони": "sony",
    "плейстейшен": "ps",
    "playstation": "ps",
    "пс": "ps",
    "иксбокс": "xbox",
    "бмв": "bmw",
    "тойота": "toyota",
    "мерседес": "mercedes",
    "ауди": "audi",
    "ваз": "lada",
    "лада": "lada",
    "хонда": "honda",
    "ниссан": "nissan",
    "найк": "nike",
    "адидас": "adidas",
    "про": "pro",
    "макс": "max",
    "мини": "mini",
    "ультра": "ultra",
    "плюс": "plus",
    "гб": "gb",
    "тб": "tb",
    "мб": "mb",
    "кг": "kg",
    "см": "cm",
    "мм": "mm",
    "мл": "ml",
    "л": "l",
    "вт": "w",
}
BRANDS = set(
    "apple samsung sony huawei honor xiaomi nokia realme asus acer lenovo hp dell "
    "nvidia amd intel makita bosch bmw toyota mercedes audi lada honda nissan kia "
    "hyundai ford subaru skoda renault volkswagen mazda nike adidas reebok puma".split()
)
PRODUCT_FAMILIES = {
    "iphone": "apple",
    "ipad": "apple",
    "macbook": "apple",
    "airpods": "apple",
    "galaxy": "samsung",
    "redmi": "xiaomi",
    "ps": "sony",
    "xbox": "microsoft",
    "rtx": "nvidia",
    "gtx": "nvidia",
}
VARIANTS = set("pro plus max mini ultra slim super lite series ti digital oled".split())
UNITS = {
    "tb": ("storage", 1024),
    "gb": ("storage", 1),
    "mb": ("storage", 1 / 1024),
    "mm": ("length", 1),
    "cm": ("length", 10),
    "l": ("volume", 1000),
    "ml": ("volume", 1),
    "kg": ("weight", 1),
    "w": ("power", 1),
}
ACCESSORY = re.compile(
    r"\b(?:чехл|чехол|бампер|накладк|пленк|защитн|кабель|зарядк|переходник|запчаст|ремонт|адаптер)"
)
PARTS_PATTERN = re.compile(r"[^\W\d_]+|\d+(?:[.,]\d+)?")
CODE_PATTERN = re.compile(r"\b(?=\w*[a-z])(?=\w*\d)[a-z0-9]{3,}\b")
PAIR_PREFIX = re.compile(r"[a-z]{1,4}$")


@lru_cache(maxsize=60_000)
def parse_product(text):
    text = text.lower().replace("ё", "е").replace("[скрыто]", " ")
    tokens = [ALIASES.get(word, word) for word in PARTS_PATTERN.findall(text)]
    words = set(tokens)
    brands = (words & BRANDS) | {PRODUCT_FAMILIES[w] for w in words & PRODUCT_FAMILIES.keys()}
    numbers, quantities = set(), set()
    codes = set(CODE_PATTERN.findall(text))
    for pos, token in enumerate(tokens):
        if not token[0].isdigit():
            continue
        value = float(token.replace(",", "."))
        suffix = tokens[pos + 1] if pos + 1 < len(tokens) else ""
        if suffix in UNITS:
            kind, factor = UNITS[suffix]
            quantities.add((kind, round(value * factor, 4)))
        else:
            numbers.add(value)
            if pos and (
                tokens[pos - 1] in PRODUCT_FAMILIES or PAIR_PREFIX.fullmatch(tokens[pos - 1])
            ):
                codes.add(tokens[pos - 1] + token)
    return (
        brands,
        numbers,
        quantities,
        codes,
        words & VARIANTS,
        bool(ACCESSORY.search(text)),
        "для" in words,
        "без" in words,
        "новый" in words or "новая" in words or "новые" in words,
    )


def product_match(query, title):
    qb, qn, qu, qc, qv, qa, qfor, qno, qnew = parse_product(query)
    tb, tn, tu, tc, tv, ta, tfor, tno, tnew = parse_product(title)
    same_unit = {k for k, _ in qu} & {k for k, _ in tu}
    conflict = any(k in same_unit and (k, v) not in tu for k, v in qu)
    return (
        bool(qb),
        bool(qb & tb),
        bool(qb and tb and not qb & tb),
        bool(qc),
        len(qc & tc),
        len(qc - tc),
        bool(qc and tc and not qc & tc),
        len(qn & tn),
        len(qn - tn),
        bool(qn and tn and not qn & tn),
        len(qu & tu),
        conflict,
        len(qv - tv),
        len(tv - qv),
        ta and not qa,
        qa and ta,
        tfor and not qfor,
        tno and not qno,
        tnew,
        qnew and tnew,
    )


def product_features(texts):
    names = (
        "has_brand brand_match brand_conflict has_code code_match code_missing code_conflict "
        "number_match number_missing number_conflict size_match size_conflict "
        "variant_missing variant_extra accessory_extra accessory_match "
        "for_extra without_extra new_offer new_match"
    ).split()
    values = np.empty((len(texts), len(names)), dtype=np.float32)
    for i, (q, t) in enumerate(zip(texts["query"], texts.title)):
        values[i] = product_match(q, t)
    result = pd.DataFrame(values, columns=["attr_" + key for key in names])
    for key in ("brand_match", "code_match", "number_match", "size_match", "accessory_extra"):
        x = result["attr_" + key]
        result["attr_relative_" + key] = x - x.groupby(texts.search_id, sort=False).transform(
            "mean"
        )
    parse_product.cache_clear()
    return result
