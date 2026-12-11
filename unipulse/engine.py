"""
UniPulse — движок анализа обращений.

Конвейер (каждый шаг объясним и проверяем):
  1. Загрузка CSV  -> нормализация колонок
  2. Извлечение деталей: аудитория, корпус, этаж, общежитие (регулярные выражения + колонки CSV)
  3. Определение темы: гибрид
        a) правила-ключевые слова (высокая точность)
        b) ML-классификатор, обученный на уверенно размеченных сообщениях (self-training),
           доразмечает сообщения без ключевых слов
        c) всё, что не подошло ни к одной теме, кластеризуется по смыслу -> «новые темы»
  4. Группировка: тема + место + временное окно (разные аудитории / разные дни = разные проблемы)
  5. Маршрутизация в подразделение по departments.csv (по смысловой близости)
  6. Карточки проблем: масштаб, почему связаны, рекомендация, приоритет

Модель смысла: sentence-transformers (если установлен и модель доступна),
иначе TF-IDF по символьным n-граммам (работает офлайн, устойчив к опечаткам).
"""
from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from datetime import timedelta

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ---------------------------------------------------------------------------
# Таксономия тем
#   scope:  room      – проблема конкретной аудитории
#           building  – проблема корпуса (или этажа)
#           dorm      – проблема общежития
#           global    – общая проблема без места (сервис, процесс)
#   window: окно времени в часах, внутри которого сообщения считаются одним инцидентом
#           (None = системная проблема, время не ограничивает)
#   family: темы одной семьи в одном месте объединяются (сеть + UComplex в 305)
# ---------------------------------------------------------------------------
TOPICS = {
    "network": dict(label="Сбой сети / интернета", family="it_access", scope="room", window=4,
                    kw=["интернет", "инет", "сети", "сеть ", "сеть,", "сеть.", "wi-fi", "wifi", "вайфа", "вай-фай",
                        "сайт", "подключ", "браузер", "страниц", "роутер", "маршрутизатор", "онлайн",
                        "нет связи", "пропала связь", "связь с внешн", "висит", "виснет", "отвалива", "доступ к сети"],
                    dept="ИТ-служба", severity=2,
                    rec="Проверить сетевое подключение {where} и уточнить причину сбоя."),
    "ucomplex": dict(label="Недоступен UComplex", family="it_access", scope="global", window=8,
                     kw=["ucomplex", "юкомплекс", "ю-комплекс", " uc ", "личный кабинет", "личного кабинета",
                         "электронный журнал"],
                     dept="ИТ-служба", severity=3,
                     rec="Проверить доступность сервера UComplex и сообщить пользователям о сроках восстановления."),
    "it_equipment": dict(label="Неисправна компьютерная техника", family="it_equipment", scope="room", window=72,
                         kw=["компьютер", "принтер", "ноутбук", "мфу", "сканер"],
                         dept="ИТ-служба", severity=1,
                         rec="Направить специалиста для диагностики техники {where}."),
    "projector": dict(label="Неисправен проектор", family="av", scope="room", window=72,
                      kw=["проектор", "проекцион", "мультимедиа", "экран", "колонк", "микрофон", "слайд",
                          "изображени", "hdmi", "картинк", "презентац", "нет сигнала"],
                      dept="Служба эксплуатации", severity=2,
                      rec="Проверить и при необходимости заменить проектор {where}."),
    "heating": dict(label="Нет отопления / холодно", family="heating", scope="building", window=96,
                    kw=["холод", "отоплен", "батаре", "топят", "куртк", "мерзн", "мёрзн", "замерза", "температур",
                        "верхней одежд"],
                    dept="Служба эксплуатации", severity=3,
                    rec="Проверить систему отопления {where}."),
    "leak": dict(label="Протечка", family="water", scope="room", window=48,
                 kw=["протек", "протечк", "капает", "капать", "лужа", "затоп", "течь", "течет", "мокр", "ведро",
                       "с потолка"],
                 dept="Служба эксплуатации", severity=3,
                 rec="Срочно осмотреть помещение {where}, устранить протечку и защитить оборудование."),
    "electricity": dict(label="Нет электричества / света", family="electricity", scope="room", window=24,
                        kw=["нет света", "свет ", "свет.", "свет,", "выбило", "ламп", "розетк", "электричеств"],
                        dept="Служба эксплуатации", severity=3,
                        rec="Проверить электроснабжение {where}."),
    "toilet": dict(label="Неисправен туалет / сантехника", family="sanitary", scope="building", window=168,
                   kw=["туалет", "санузел", "унитаз", "раковин"],
                   dept="Служба эксплуатации", severity=2,
                   rec="Проверить сантехнику {where}."),
    "maintenance": dict(label="Ремонт / уборка помещения", family="maintenance", scope="room", window=168,
                        kw=["стул", "парт", "доска", "мебел", "лифт", "грязн", "уборк", "окно", "дверь"],
                        dept="Служба эксплуатации", severity=1,
                        rec="Передать заявку на ремонт/уборку {where}."),
    "documents": dict(label="Задержка выдачи справок", family="documents", scope="global", window=None,
                      kw=["справк", "документ об обучении", "документ с места"],
                      dept="Деканат", severity=2,
                      rec="Проверить очередь заявок на справки и сроки их выдачи; сообщить студентам сроки."),
    "schedule": dict(label="Ошибки в расписании", family="schedule", scope="global", window=None,
                     kw=["расписани", "перенесли", "перенос в", "перенос из", "кабинет на сайте",
                         "старая аудитория"],
                     dept="Деканат", severity=2,
                     rec="Сверить расписание в UComplex и на стенде, исправить указанные ошибки."),
    "study_process": dict(label="Вопросы учебного процесса", family="study", scope="global", window=None,
                          kw=["пересдач", "ведомост", "зачет", "аттестац", "зачётк", "зачетк", "экзамен", "сесси"],
                          dept="Деканат", severity=1,
                          rec="Ответить на вопросы студентов; при повторах — опубликовать разъяснение."),
    "canteen": dict(label="Очереди в столовой", family="canteen", scope="global", window=None,
                    kw=["столов", "касс", "пообедать", "поесть", "раздач", "обед"],
                    dept="Комбинат питания", severity=1,
                    rec="Оценить загрузку столовой на больших переменах (доп. касса, раздача)."),
    "buffet": dict(label="Буфет / ассортимент", family="buffet", scope="building", window=None,
                   kw=["буфет", "кофе", "ассортимент"],
                   dept="Комбинат питания", severity=1,
                   rec="Проверить ассортимент буфета {where}."),
    "dorm": dict(label="Бытовые проблемы в общежитии", family="dorm", scope="dorm", window=96,
                 kw=["общежит", "общаг"],
                 dept="Отдел по работе с общежитиями", severity=3,
                 rec="Проверить коммунальные услуги {where}."),
    "turnstile": dict(label="Не работает турникет / пропускной режим", family="access", scope="building", window=6,
                      kw=["турникет", "считыва", "не срабатыва", "не читает", "не пропуска", "на входе"],
                      dept="Служба безопасности", severity=2,
                      rec="Проверить турникеты {where}, при необходимости организовать проход вручную."),
    "pass": dict(label="Вопросы по пропуску", family="pass", scope="global", window=None,
                 kw=["пропуск", "студенческий билет", "студенческий"],
                 dept="Служба безопасности", severity=1,
                 rec="Разъяснить порядок восстановления пропуска."),
    "textbooks": dict(label="Не хватает учебной литературы", family="textbooks", scope="global", window=None,
                      kw=["учебник", "литератур"],
                      dept="Библиотека", severity=1,
                      rec="Проверить наличие экземпляров учебников, рассмотреть докупку или электронный доступ."),
    "library": dict(label="Работа библиотеки", family="library", scope="global", window=None,
                    kw=["библиотек", "читальн", "книг", "числится за мной"],
                    dept="Библиотека", severity=1,
                    rec="Рассмотреть обращения о работе библиотеки."),
    # --- темы, добавленные по зонам ответственности из departments.csv официального кейса ---
    "ebs": dict(label="Доступ к электронной библиотеке (ЭБС)", family="ebs", scope="global", window=None,
                kw=["эбс", "лань", "лани", "электронной библиотек", "электронным учебник", "электронное пособие"],
                dept="Библиотека", severity=1,
                rec="Проверить доступ к ЭБС (подписка, удалённая авторизация) и опубликовать понятную инструкцию."),
    "scholarship": dict(label="Стипендия: задержка выплаты", family="scholarship", scope="global", window=None,
                        kw=["стипенд", "перечислен", "поступлени"],
                        dept="Бухгалтерия", severity=2,
                        rec="Проверить статус перечисления стипендии и сообщить студентам сроки."),
    "financial_aid": dict(label="Материальная помощь: нет информации", family="financial_aid", scope="global",
                          window=None, kw=["материальн", "матпомощ"],
                          dept="Социальная работа", severity=1,
                          rec="Опубликовать актуальные сроки и порядок приёма заявлений на материальную помощь."),
    "conference": dict(label="Регистрация на конференцию не работает", family="conference", scope="global",
                       window=None, kw=["конференц", "регистрац", "анкет", "отправка заявки"],
                       dept="Научный отдел", severity=2,
                       rec="Проверить форму регистрации (включая мобильную версию) и продлить приём при сбое."),
    "seminar": dict(label="Нет подтверждения записи на семинар", family="seminar", scope="global", window=None,
                    kw=["семинар", "подтверждени", "уведомление не пришло"],
                    dept="Научный отдел", severity=1,
                    rec="Проверить рассылку подтверждений и сообщить участникам их статус."),
    "contest": dict(label="Противоречивые сроки конкурса / тезисов", family="contest", scope="global", window=None,
                    kw=["тезис", "конкурс", "дедлайн", "дата подачи"],
                    dept="Научный отдел", severity=1,
                    rec="Сверить сроки в новости, положении и форме; опубликовать одну актуальную дату."),
    "transfer": dict(label="Неясный порядок перевода", family="transfer", scope="global", window=None,
                     kw=["перевод", "перевест", "перечень документов", "требования к заявлению"],
                     dept="Отдел студенческих кадров", severity=1,
                     rec="Сверить порядок на сайте и в деканате, опубликовать единый перечень документов."),
    "academic_leave": dict(label="Неясный порядок академического отпуска", family="academic_leave",
                           scope="global", window=None, kw=["академ"],
                           dept="Отдел студенческих кадров", severity=1,
                           rec="Опубликовать пошаговую инструкцию и образец заявления на академический отпуск."),
    "payment": dict(label="Не проходит оплата картой", family="payment", scope="building", window=24,
                    kw=["терминал", "оплат", "картой", "карта"],
                    dept="Комбинат питания", severity=2,
                    rec="Проверить платёжный терминал {where}, временно обеспечить другой способ оплаты."),
}
# В «типе» (topic) сначала проверяются более специфичные правила
RULE_ORDER = ["contest", "seminar", "conference", "documents", "academic_leave", "transfer", "scholarship",
              "financial_aid", "ebs", "payment", "dorm", "turnstile", "schedule", "ucomplex", "textbooks", "leak",
              "heating",
              "projector", "it_equipment", "electricity", "toilet", "canteen", "buffet", "network",
              "study_process", "pass", "library", "maintenance"]

OTHER = "other"
ROOM_GAP_H = 48     # в одной аудитории пауза > 48 ч = новый инцидент (сеть в 3-21: 02.12 и 08.12)
ROUTE_MIN_SIM = 0.25
CONTEXT_MIN_SIM = {"tfidf": 0.12, "neural": 0.30}  # «то же место и время» + хотя бы слабое сходство по смыслу
GLOBAL_GAP_H = 36   # для системных проблем (справки, стипендия…): пауза > 36 ч = новая волна

# ---------------------------------------------------------------------------
# 1. Загрузка
# ---------------------------------------------------------------------------
COLUMN_ALIASES = {
    "id": ["id", "ид", "номер", "appeal_id"],
    "datetime": ["datetime", "date_time", "дата и время", "дата_время", "timestamp", "created_at", "время", "date"],
    "text": ["text", "текст", "текст обращения", "message", "сообщение", "обращение"],
    "building": ["building", "корпус"],
    "room": ["room", "аудитория", "кабинет", "auditorium"],
}


def _norm_col(c: str) -> str:
    return str(c).strip().lower().replace("﻿", "")


def parse_datetimes(s: pd.Series) -> pd.Series:
    """ISO (2026-12-01 09:10) и русский формат (01.12.2026 09:10) в одной колонке."""
    s = s.astype(str).str.strip()
    iso = pd.to_datetime(s.where(s.str.match(r"^\d{4}-")), errors="coerce", format="mixed")
    ru = pd.to_datetime(s.where(~s.str.match(r"^\d{4}-")), errors="coerce", dayfirst=True, format="mixed")
    return iso.fillna(ru)


def load_appeals(src) -> pd.DataFrame:
    """Принимает путь/файл CSV или DataFrame. Терпим к разным названиям колонок и разделителям."""
    if isinstance(src, pd.DataFrame):
        df = src.copy()
    else:
        df = pd.read_csv(src, sep=None, engine="python", dtype=str, encoding="utf-8-sig")
    cols = {_norm_col(c): c for c in df.columns}
    out = pd.DataFrame()
    for target, aliases in COLUMN_ALIASES.items():
        found = next((cols[a] for a in aliases if a in cols), None)
        out[target] = df[found] if found is not None else ""
    # дата и время могут прийти в двух колонках
    if (out["datetime"] == "").all() and "date" in cols and "time" in cols:
        out["datetime"] = df[cols["date"]].astype(str) + " " + df[cols["time"]].astype(str)
    if (out["text"] == "").all():
        # берём самую «текстовую» колонку
        txt_col = max(df.columns, key=lambda c: df[c].astype(str).str.len().mean())
        out["text"] = df[txt_col]
    out = out.fillna("")
    for c in out.columns:
        out[c] = out[c].astype(str).str.strip().replace({"nan": "", "None": ""})
    if (out["id"] == "").any():
        out.loc[out["id"] == "", "id"] = [f"auto{i}" for i in range((out["id"] == "").sum())]
    out["dt"] = parse_datetimes(out["datetime"])
    out = out[out["text"] != ""].reset_index(drop=True)
    return out


def load_departments(src) -> pd.DataFrame:
    if src is None:
        return pd.DataFrame(columns=["department", "responsibility", "question_types"])
    df = src.copy() if isinstance(src, pd.DataFrame) else pd.read_csv(src, sep=None, engine="python", dtype=str,
                                                                           encoding="utf-8-sig")
    df.columns = [_norm_col(c) for c in df.columns]
    name_col = next((c for c in df.columns if c in ("department", "name", "подразделение", "название")), df.columns[0])
    useful = [c for c in df.columns if c != name_col and re.search(
        r"name|назван|respons|ответствен|scope|функц|question|вопрос|описан|descr", c)]
    rest = useful or [c for c in df.columns if c != name_col]
    return pd.DataFrame({
        "department": df[name_col].astype(str).str.strip(),
        "profile": df[rest].fillna("").astype(str).agg(" ".join, axis=1) if rest else "",
    })


# ---------------------------------------------------------------------------
# 2. Извлечение деталей
# ---------------------------------------------------------------------------
RE_ROOM = [
    re.compile(r"(?<![\d.-])(\d-\d{2})(?:-?[йя])?(?![\d.])", re.I),            # «3-21», «в 3-21-й»
    re.compile(r"^\s*(\d{3}[а-я]?)\s*(?:ауд\w*\.?)?\s*[:\-—–]", re.I),       # «512: ...», «214 ауд — ...»
    re.compile(r"(?:ауд(?:итори\w*)?|каб(?:инет\w*)?)\.?\s*(?:№\s*)?(\d{2,4}[а-я]?)\b", re.I),
    re.compile(r"\b(\d{3})\s*-?\s*(?:й|ой|ая|я)\b", re.I),            # «в 305-й»
    re.compile(r"\b(?:в|во|из)\s+(\d{3})\b(?!\s*(?:минут|час|руб|%|ошиб))", re.I),
]
RE_BUILDING = [
    re.compile(r"корпус\w*\s*(?:№\s*)?(\d+)", re.I),
    re.compile(r"(\d+)\s*-?\s*(?:м|й|ом|ой)?\s+корпус", re.I),
    re.compile(r"\(\s*(\d+)\s+корпус", re.I),
]
RE_MAIN_BUILDING = re.compile(r"главн\w*\s+корпус", re.I)
RE_FLOOR = re.compile(r"(\d+)\s*-?\s*(?:м|ом|й)?\s*этаж", re.I)
RE_DORM = re.compile(r"(?:общежити\w*|общаг\w*)\s*(?:№|номер|n)?\s*(\d+)", re.I)


def _first(patterns, text):
    for p in patterns:
        m = p.search(text)
        if m:
            return m.group(1)
    return ""


def extract_details(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    t = df["text"]
    df["room_x"] = [r or _first(RE_ROOM, s) for r, s in zip(df["room"], t)]
    b_txt = [_first(RE_BUILDING, s) or ("главный" if RE_MAIN_BUILDING.search(s) else "") for s in t]
    df["building_x"] = [b or bt for b, bt in zip(df["building"], b_txt)]
    df["floor_x"] = [(m.group(1) if (m := RE_FLOOR.search(s)) else "") for s in t]
    df["dorm_x"] = [(m.group(1) if (m := RE_DORM.search(s)) else "") for s in t]
    # аудитория -> корпус, если в данных где-то уже встречалась эта пара
    pairs = df[(df.room_x != "") & (df.building_x != "")].groupby("room_x")["building_x"].agg(
        lambda s: s.value_counts().index[0])
    df["building_x"] = [b or pairs.get(r, "") if r else b for b, r in zip(df["building_x"], df["room_x"])]
    return df


# ---------------------------------------------------------------------------
# Лемматизация (pymorphy3): «мёрзнем» -> «мерзнуть», «столовке» -> «столовка»
# ---------------------------------------------------------------------------
try:
    import pymorphy3
    _MORPH = pymorphy3.MorphAnalyzer()
except Exception:  # без pymorphy3 всё работает, но хуже понимает формы слов
    _MORPH = None
_LEMMA_CACHE: dict = {}


def lemmatize(text: str) -> str:
    words = re.findall(r"[а-яёa-z0-9-]+", text.lower().replace("ё", "е"))
    if _MORPH is None:
        return " ".join(words)
    out = []
    for w in words:
        if w not in _LEMMA_CACHE:
            _LEMMA_CACHE[w] = _MORPH.parse(w)[0].normal_form.replace("ё", "е")
        out.append(_LEMMA_CACHE[w])
    return " ".join(out)


# ---------------------------------------------------------------------------
# 3. Смысловая модель
# ---------------------------------------------------------------------------
class SemanticModel:
    """Векторизация текста: нейросетевые эмбеддинги, если доступны, иначе TF-IDF символьных n-грамм."""

    ST_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    _ST_CACHE = None

    def __init__(self, prefer_neural: bool = True):
        self.kind = "tfidf"
        self._st = None
        if prefer_neural:
            try:
                if SemanticModel._ST_CACHE is None:  # модель грузится один раз на процесс, а не на каждый анализ
                    from sentence_transformers import SentenceTransformer  # noqa
                    SemanticModel._ST_CACHE = SentenceTransformer(self.ST_MODEL)
                if SemanticModel._ST_CACHE is False:
                    raise RuntimeError("нейросеть недоступна")
                self._st = SemanticModel._ST_CACHE
                self.kind = "neural"
            except Exception:
                SemanticModel._ST_CACHE = False  # не пытаемся снова на каждом анализе
                self._st = None
        self._tfidf = None

    def _clean(self, s):
        if self.kind == "neural":
            return s.strip()
        s = lemmatize(s)
        s = re.sub(r"\d+", " ", s)
        return re.sub(r"\s+", " ", s).strip()

    def fit(self, texts):
        if self.kind == "tfidf":
            self._tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1, sublinear_tf=True)
            self._tfidf.fit([self._clean(t) for t in texts])
        return self

    def encode(self, texts):
        texts = [self._clean(t) for t in texts]
        if self.kind == "neural":
            return self._st.encode(texts, normalize_embeddings=True)
        return self._tfidf.transform(texts)


# ---------------------------------------------------------------------------
# 4. Определение темы
# ---------------------------------------------------------------------------
def rule_topic(text: str):
    raw = text.lower().replace("ё", "е")
    s = " " + raw + " | " + lemmatize(raw) + " "
    for key in RULE_ORDER:
        hits = [k for k in TOPICS[key]["kw"] if k.replace("ё", "е") in s]
        if hits:
            return key, hits
    return None, []


def classify_topics(df: pd.DataFrame, model: SemanticModel, min_sim: float | None = None, k: int = 5) -> pd.DataFrame:
    df = df.copy()
    topics, how, conf, evidence = [], [], [], []
    for s in df["text"]:
        key, hits = rule_topic(s)
        topics.append(key)
        how.append("правило" if key else "")
        conf.append(1.0 if key else 0.0)
        evidence.append(", ".join(sorted(set(h.strip(" ,.") for h in hits))))
    df["topic"], df["topic_how"], df["topic_conf"], df["evidence"] = topics, how, conf, evidence
    if min_sim is None:
        min_sim = 0.55 if model.kind == "neural" else 0.35

    # Self-training: сообщения без ключевых слов относим к теме самых похожих
    # уже размеченных сообщений (k ближайших соседей по смыслу). Объяснимо: видно, на что похоже.
    X = model.encode(df["text"].tolist())
    labeled = np.where(df["topic"].notna().values)[0]
    unlabeled = np.where(df["topic"].isna().values)[0]
    df["similar_to"] = ""
    if len(labeled) >= 5 and len(unlabeled):
        sims = cosine_similarity(X[unlabeled], X[labeled])
        lab_topics = df["topic"].values[labeled]
        rooms = df["room_x"].values if "room_x" in df else np.array([""] * len(df))
        dts = df["dt"].values if "dt" in df else None
        for j, i in enumerate(unlabeled):
            # Контекст: в той же аудитории примерно в то же время уже есть сообщения с понятной темой →
            # выбираем среди них самое близкое по смыслу («на задних рядах 210 темно» ↔ «в 210 не горят лампы»)
            if rooms[i] and dts is not None and pd.notna(dts[i]):
                near = [o for o in range(len(labeled)) if rooms[labeled[o]] == rooms[i] and pd.notna(dts[labeled[o]])
                        and abs(pd.Timestamp(dts[labeled[o]]) - pd.Timestamp(dts[i])) <= timedelta(
                            hours=TOPICS[lab_topics[o]]["window"] or ROOM_GAP_H)
                        and sims[j, o] >= CONTEXT_MIN_SIM[model.kind]]
                if near:
                    o = max(near, key=lambda o: sims[j, o])
                    df.at[i, "topic"] = lab_topics[o]
                    df.at[i, "topic_how"] = "ИИ: то же место и время"
                    df.at[i, "topic_conf"] = round(float(sims[j, o]), 2)
                    df.at[i, "similar_to"] = df["id"].iloc[labeled[o]]
                    continue
            order = sims[j].argsort()[::-1][:k]
            votes = Counter()
            for o in order:
                votes[lab_topics[o]] += sims[j, o]
            best, w = votes.most_common(1)[0]
            share = w / max(sum(votes.values()), 1e-9)
            top_sim = sims[j, order[0]]
            if top_sim >= min_sim and share >= 0.6:
                df.at[i, "topic"] = best
                df.at[i, "topic_how"] = "ML-модель"
                df.at[i, "topic_conf"] = round(float(top_sim * share), 2)
                df.at[i, "similar_to"] = df["id"].iloc[labeled[order[0]]]
    df["topic"] = df["topic"].fillna(OTHER)
    df.loc[df.topic == OTHER, "topic_how"] = "не распознано"
    model.last_X = X  # не в df.attrs: pandas копирует attrs при каждом обращении к колонке (медленно)
    return df


# ---------------------------------------------------------------------------
# 5. Группировка
# ---------------------------------------------------------------------------
def _place_key(row, scope):
    if scope == "room":
        if row.room_x:
            return ("room", row.room_x)
        if row.building_x:
            return ("building", row.building_x)
        return None
    if scope == "building":
        if row.building_x:
            key = ("building", row.building_x)
            return key + (("floor", row.floor_x),) if row.topic == "toilet" and row.floor_x else key
        if row.room_x:
            return ("room", row.room_x)
        return None
    if scope == "dorm":
        return ("dorm", row.dorm_x) if row.dorm_x else None
    return ("global",)


def _split_by_time(rows: pd.DataFrame, window_h):
    """Делит сообщения на инциденты: новый инцидент, если пауза больше окна."""
    if window_h is None or rows["dt"].isna().all():
        return [rows.index.tolist()]
    rows = rows.sort_values("dt")
    groups, cur, last = [], [], None
    for i, t in zip(rows.index, rows["dt"]):
        if last is not None and pd.notna(t) and (t - last) > timedelta(hours=window_h):
            groups.append(cur)
            cur = []
        cur.append(i)
        if pd.notna(t):
            last = t
    groups.append(cur)
    return groups


def group_messages(df: pd.DataFrame, model: SemanticModel, other_sim: float | None = None) -> pd.DataFrame:
    df = df.copy()
    if other_sim is None:
        other_sim = 0.60 if model.kind == "neural" else 0.30
    df["group"] = -1
    gid = 0
    orphans = []  # сообщения без места для «локальных» тем

    # Семья + место -> кандидаты в группу; затем деление по времени
    df["family"] = [TOPICS[t]["family"] if t in TOPICS else OTHER for t in df.topic]
    keyed = {}
    for i, row in df.iterrows():
        if row.topic == OTHER:
            continue
        scope = TOPICS[row.topic]["scope"]
        # UComplex с указанной аудиторией — это, скорее всего, проблема сети в аудитории
        if row.topic == "ucomplex" and row.room_x:
            scope = "room"
        key = _place_key(row, scope)
        if key is None:
            orphans.append(i)
            continue
        keyed.setdefault((row.family,) + key, []).append(i)

    for key, idxs in keyed.items():
        rows = df.loc[idxs]
        window = max(TOPICS[t]["window"] or 10 ** 6 for t in rows.topic.unique())
        # системная проблема без окна: новая «волна» обращений после паузы > GLOBAL_GAP_H — отдельный инцидент
        window = GLOBAL_GAP_H if window >= 10 ** 6 else window
        for g in _split_by_time(rows, window):
            df.loc[g, "group"] = gid
            gid += 1

    # Сообщения без места: прикрепляем к группе той же семьи, если она одна по времени
    for i in orphans:
        row = df.loc[i]
        # без места прикрепляем только к «свежему» инциденту той же семьи (≤ 6 ч)
        win = min(TOPICS[row.topic]["window"] or 6, 6)
        cands = []
        for g, rows in df[(df.group >= 0) & (df.family == row.family)].groupby("group"):
            t = row["dt"]
            if pd.isna(t) or rows["dt"].isna().all():
                cands.append(g)
                continue
            lo, hi = rows["dt"].min() - timedelta(hours=win), rows["dt"].max() + timedelta(hours=win)
            if lo <= t <= hi:
                cands.append(g)
        if len(cands) == 1:
            df.at[i, "group"] = cands[0]
            df.at[i, "attached"] = True
        else:
            df.at[i, "group"] = gid
            gid += 1

    # Нераспознанное сообщение из той же аудитории в то же время, что и известный инцидент, —
    # скорее всего про него («на задних рядах 210 темно» рядом с «в 210 не горят лампы»).
    # Если кандидатов несколько (в 3-21 одновременно холодно и нет сети) — выбирает ИИ по смыслу.
    X = model.last_X
    for i in df.index[(df.topic == OTHER) & (df.room_x != "")]:
        t = df.at[i, "dt"]
        cands = []
        for g, rows in df[(df.group >= 0) & (df.room_x == df.at[i, "room_x"])].groupby("group"):
            win = max(TOPICS[x]["window"] or ROOM_GAP_H for x in rows.topic.unique() if x in TOPICS)
            if pd.isna(t) or rows.dt.isna().all() or (
                    rows.dt.min() - timedelta(hours=win) <= t <= rows.dt.max() + timedelta(hours=win)):
                cands.append((g, rows.index.tolist()))
        if not cands:
            continue
        if len(cands) > 1:
            sims = [float(cosine_similarity(X[[i]], X[idx]).mean()) for _, idx in cands]
            g, idx = cands[int(np.argmax(sims))]
        else:
            g, idx = cands[0]
        df.at[i, "group"] = g
        df.at[i, "topic"] = df.loc[idx, "topic"].mode().iat[0]
        df.at[i, "topic_how"] = "ИИ: то же место и время"
        df.at[i, "attached"] = True

    # «Новые темы»: нераспознанные сообщения группируем по смыслу
    other_idx = df.index[(df.topic == OTHER) & (df.group < 0)].tolist()
    if other_idx:
        X = model.last_X
        sub = X[other_idx]
        sim = cosine_similarity(sub)
        assigned = {}
        for a in range(len(other_idx)):
            if a in assigned:
                continue
            assigned[a] = gid
            for b in range(a + 1, len(other_idx)):
                if b not in assigned and sim[a, b] >= other_sim:
                    assigned[b] = gid
            gid += 1
        for a, g in assigned.items():
            df.at[other_idx[a], "group"] = g
    if "attached" not in df:
        df["attached"] = False
    df["attached"] = df["attached"].fillna(False)
    return df


# ---------------------------------------------------------------------------
# 6. Маршрутизация и карточки
# ---------------------------------------------------------------------------
# Описание «типового» исполнителя: помогает найти отдел, даже если в departments.csv он назван иначе
HINT_PROFILES = {
    "ИТ-служба": "информационные технологии сеть интернет wi-fi компьютеры UComplex учётные записи",
    "Служба эксплуатации": "здания ремонт хозяйственная часть отопление электричество сантехника водоснабжение "
                           "протечки проекторы оборудование аудиторий уборка",
    "Деканат": "учебный отдел справки документы расписание учебный процесс",
    "Комбинат питания": "столовая буфет питание",
    "Отдел по работе с общежитиями": "общежития студгородок проживание горячая вода",
    "Служба безопасности": "охрана пропуска турникеты безопасность",
    "Библиотека": "библиотека учебники литература читальный зал",
}


# Чем тема является «с точки зрения структуры вуза» — общие слова, которыми отделы описывают свои зоны
ROUTE_HINTS = {
    "leak": "ремонт инженерных систем вода крыша потолок помещений",
    "toilet": "ремонт инженерных систем вода водоснабжение сантехника помещений",
    "projector": "презентационное оборудование техническое обеспечение диагностика оборудования",
    "it_equipment": "компьютерное оборудование техническое обеспечение диагностика",
    "electricity": "ремонт инженерных систем свет электроснабжение",
    "heating": "ремонт инженерных систем отопление",
    "maintenance": "ремонт помещений мебель окна двери",
}


def route_departments(topic_keys, sample_texts, departments: pd.DataFrame):
    """Возвращает отдел для каждой темы. Сначала — совпадение названия из таксономии,
    иначе — смысловая близость описания темы к зоне ответственности отдела."""
    if departments.empty:
        return [TOPICS.get(k, {}).get("dept", "Требует ручной маршрутизации") for k in topic_keys]
    names = departments["department"].tolist()
    lower = {n.lower(): n for n in names}
    # Словарь и веса слов учим только на описаниях отделов (+ типовые подсказки): так решение по одной теме
    # не зависит от того, какие ещё обращения пришли в этот раз.
    vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True, preprocessor=lemmatize)
    profiles = (departments["department"] + " " + departments["profile"]).tolist()
    vec.fit(profiles + list(HINT_PROFILES.values()))
    P = vec.transform(profiles)
    # Подсказка «типового» отдела нужна, только если в departments.csv почти нет описаний зон ответственности
    poor = departments["profile"].astype(str).str.len().mean() < 180
    out = []
    for k, sample in zip(topic_keys, sample_texts):
        hint = TOPICS.get(k, {}).get("dept", "")
        if hint and hint.lower() in lower:
            out.append(lower[hint.lower()])
            continue
        # Запрос = тема + её признаки + сами обращения группы (то, что реально написали люди).
        # Подсказка «типового» исполнителя — с малым весом: у вуза своя структура отделов.
        # Известная тема → запрос из описания темы (слова о месте и времени в обращениях только мешают);
        # новая тема → запрос из самих обращений группы.
        q = (TOPICS[k]["label"] + " " + " ".join(TOPICS[k]["kw"]) + " " + ROUTE_HINTS.get(k, "") + " "
             + (HINT_PROFILES.get(hint, "") if poor else "") if k in TOPICS else clean_text(sample))
        sims = cosine_similarity(vec.transform([q]), P)[0]
        min_sim = 0.05 if k in TOPICS else ROUTE_MIN_SIM  # для нераспознанных тем — только при явном сходстве
        out.append(names[int(sims.argmax())] if sims.max() > min_sim else "Требует ручной маршрутизации")
    return out


def _where(place: str) -> str:
    """«корпус 3 (6 ауд.)» -> «в корпусе 3», «ауд. 305» -> «в ауд. 305»."""
    p = re.sub(r",\s*\d+ ауд\.$", "", place or "")
    if not p:
        return "в указанном месте"
    p = re.sub(r"^главный корпус", "главном корпусе", p)
    p = re.sub(r"^корпус", "корпусе", p)
    p = re.sub(r"^общежитие", "общежитии", p)
    return "в " + p


def _fmt_span(t0, t1):
    if pd.isna(t0):
        return ""
    if pd.isna(t1) or t0 == t1:
        return t0.strftime("%d.%m %H:%M")
    if t0.date() == t1.date():
        return f"{t0.strftime('%d.%m %H:%M')}–{t1.strftime('%H:%M')}"
    return f"{t0.strftime('%d.%m')}–{t1.strftime('%d.%m')}"


def _duration(t0, t1):
    if pd.isna(t0) or pd.isna(t1):
        return ""
    m = int((t1 - t0).total_seconds() // 60)
    if m < 90:
        return f"{m} мин"
    if m < 48 * 60:
        return f"{round(m / 60)} ч"
    return f"{round(m / 1440)} дн"


def _plural(n, one, few, many):
    n10, n100 = n % 10, n % 100
    if n10 == 1 and n100 != 11:
        return one
    if 2 <= n10 <= 4 and not 12 <= n100 <= 14:
        return few
    return many


def build_problems(df: pd.DataFrame, departments: pd.DataFrame) -> pd.DataFrame:
    problems = []
    for g, rows in df.groupby("group"):
        rows = rows.sort_values("dt")
        topic = rows.topic.value_counts().index[0]
        n = len(rows)
        rooms = [r for r in rows.room_x if r]
        blds = [b for b in rows.building_x if b]
        dorms = [d for d in rows.dorm_x if d]
        floors = [f for f in rows.floor_x if f]
        place = ""
        _b = lambda b: (f"корпус {b}" if re.fullmatch(r"\d+[а-я]?", b) else b) if b != "главный" else "главный корпус"
        rooms = rooms if len(rooms) * 10 >= n * 4 else []     # место — только если его указывают ≥ 40 %
        blds = blds if len(blds) * 2 >= n else []             # корпус — если указан хотя бы у половины
        if dorms:
            place = f"общежитие №{Counter(dorms).most_common(1)[0][0]}"
        elif topic in TOPICS and TOPICS[topic]["scope"] == "building" and blds:
            place = _b(Counter(blds).most_common(1)[0][0])
            if floors and topic == "toilet":
                place += f", {Counter(floors).most_common(1)[0][0]} этаж"
            if len(set(rooms)) > 1:
                place += f", {len(set(rooms))} ауд."
        elif rooms:
            r = Counter(rooms).most_common(1)[0][0]
            place = f"ауд. {r}"
        elif blds:
            place = _b(Counter(blds).most_common(1)[0][0])

        t0, t1 = rows.dt.min(), rows.dt.max()
        if topic == OTHER:
            if "medoid" in rows and rows.medoid.any():
                # название новой темы = самое типичное обращение группы (медоид), без формул вежливости
                med = clean_text(rows[rows.medoid].text.iloc[0])
                label = "«" + (med[:70] + "…" if len(med) > 70 else med) + "»"
            else:
                words = _top_words(rows.text.tolist())
                label = "Прочее: " + (", ".join(words) if words else rows.text.iloc[0][:40])
        else:
            label = TOPICS[topic]["label"]
        title = ("Возможная проблема: " if n > 1 else "") + label + (f" — {place}" if place else "")

        # Почему связаны — только наблюдаемые факты
        why = []
        if place:
            why.append(f"одно место ({place})")
        if n > 1 and pd.notna(t0):
            win = TOPICS.get(topic, {}).get("window")
            why.append(f"близкое время ({_duration(t0, t1)})" if win else f"повторяется с {t0.strftime('%d.%m')}")
        ev = Counter(e for es in rows.evidence for e in es.split(", ") if e)
        if ev:
            why.append("общие признаки: " + ", ".join(w for w, _ in ev.most_common(4)))
        if "cohesion" in rows and n > 1 and pd.notna(rows.cohesion.iloc[0]):
            why.append(f"близки по смыслу (ИИ, средняя схожесть {rows.cohesion.iloc[0]:.2f})")
        if (rows.topic_how == "ИИ-группа").any():
            why.append(f"{(rows.topic_how == 'ИИ-группа').sum()} сообщ. без ключевых слов отнесены ИИ по смыслу")
        if (rows.topic_how == "ML-модель").any():
            why.append(f"{(rows.topic_how == 'ML-модель').sum()} сообщ. без ключевых слов отнесены "
                       f"ML-моделью по сходству с другими обращениями")
        if rows.attached.any():
            why.append(f"{int(rows.attached.sum())} сообщ. без указания места прикреплены по теме и времени")
        if topic != OTHER and rows.topic.nunique() > 1:
            why.append("смежные темы: " + ", ".join(TOPICS[t]["label"].lower() for t in rows.topic.unique()
                                                    if t != topic and t in TOPICS))

        sev = TOPICS.get(topic, {}).get("severity", 1)
        score = n * (1 + 0.5 * sev)
        if TOPICS.get(topic, {}).get("window") and n >= 3:
            score *= 1.5  # активный инцидент
        problems.append(dict(
            group=g, topic=topic, title=title, label=label, place=place, count=n,
            ids=rows.id.tolist(), first=t0, last=t1, span=_fmt_span(t0, t1),
            scale=f"{n} {_plural(n, 'сообщение', 'сообщения', 'сообщений')}" +
                  (f" за {_duration(t0, t1)}" if n > 1 and _duration(t0, t1) else ""),
            why="; ".join(why) if why else "одиночное обращение",
            rec=(TOPICS[topic]["rec"].format(where=_where(place)) if topic in TOPICS
                 else "Рассмотреть обращение вручную и определить ответственного."),
            score=score, sample=" ".join(rows.text.head(5)),
            confidence=round(float(rows.topic_conf.mean()), 2),
        ))
    P = pd.DataFrame(problems)
    if P.empty:
        return P
    P["department"] = route_departments(P.topic.tolist(), P["sample"].tolist(), departments)
    # Высокий: массовая проблема или опасная (протечка, свет, отопление) с несколькими обращениями
    sev = P.topic.map(lambda t: TOPICS.get(t, {}).get("severity", 1))
    high = (P.score >= 40) | ((sev >= 3) & (P["count"] >= 3))
    mid = (P.score >= 8) & ~high
    P["priority"] = np.where(high, "Высокий", np.where(mid, "Средний", "Низкий"))
    P["_rank"] = P.priority.map({"Высокий": 0, "Средний": 1, "Низкий": 2})
    P = P.sort_values(["_rank", "score", "count"], ascending=[True, False, False]).drop(columns="_rank")
    P = P.reset_index(drop=True)
    P["problem_no"] = np.arange(1, len(P) + 1)
    return P


STOP = set("в во на не нет и а но что как с со у к по за из от до для это уже очень просьба срочно решить "
           "здравствуйте можно нельзя ли где когда кто почему мне нам вы мы я он она они его её все всё "
           "будет есть был была было быть ещё еще же бы то так".split())


def _top_words(texts, k=3):
    c = Counter()
    for t in texts:
        for w in re.findall(r"[а-яёa-z]{4,}", t.lower()):
            if w not in STOP:
                c[w] += 1
    return [w for w, _ in c.most_common(k)]


# ---------------------------------------------------------------------------
# 5b. Смысловая группировка (основной режим): ИИ группирует, правила — только «предохранители»
# ---------------------------------------------------------------------------
# Формулы вежливости и «куда обратиться?» не несут смысла проблемы, но делают тексты похожими друг на друга
POLITE = [r"здравствуйте", r"добрый (?:день|вечер|утро)", r"доброе утро", r"подскажите,?\s*пожалу\w*:?",
          r"подскажите,?\s*куда обратиться\??", r"к кому (?:можно )?обратиться\??", r"куда обратиться\??",
          r"можно (?:проверить|уточнить)\??", r"проверьте,?\s*пожалуйста\.?", r"проблема пока сохраняется\.?",
          r"нужна помощь\.?", r"у других тоже так\.?", r"пожалуйста", r"спасибо"]
_RE_POLITE = re.compile("|".join(POLITE), re.I)
SEM_THRESHOLD = {"neural": 0.55, "tfidf": 0.80}   # порог косинусного расстояния для объединения


def clean_text(t: str) -> str:
    t = _RE_POLITE.sub(" ", str(t))
    return re.sub(r"\s+", " ", t).strip(" .,:;!?-") or str(t)


def embed_for_clustering(texts, model: "SemanticModel"):
    """Смысловые векторы обращений.
    neural: многоязычная нейросеть (sentence-transformers).
    tfidf:  офлайн-вариант — TF-IDF по леммам и n-граммам символов + LSA (TruncatedSVD):
            модель сама выучивает на корпусе, какие слова встречаются в похожих контекстах."""
    from scipy.sparse import hstack
    from sklearn.decomposition import TruncatedSVD
    from sklearn.preprocessing import normalize
    clean = [clean_text(t) for t in texts]
    if model.kind == "neural":
        return np.asarray(model._st.encode(clean, normalize_embeddings=True))
    lem = [re.sub(r"\d+", " ", lemmatize(t)) for t in clean]
    w = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, token_pattern=r"(?u)\b[а-яa-z][а-яa-z-]+\b")
    c = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    X = hstack([w.fit_transform(lem), c.fit_transform(lem)]).tocsr()
    k = min(150, X.shape[0] - 1, X.shape[1] - 1)
    if k >= 10:
        X = TruncatedSVD(n_components=k, random_state=0).fit_transform(X)
        return normalize(X)
    return normalize(X).toarray()


def _attach(members, subgroups, S):
    """Сообщения без признака присоединяем к самой близкой по смыслу подгруппе."""
    keys = list(subgroups)
    for i in members:
        best = max(keys, key=lambda k: S[i, subgroups[k]].mean())
        subgroups[best].append(i)
    return subgroups


def _split_by(idx, key_of, S):
    keyed, loose = {}, []
    for i in idx:
        k = key_of(i)
        (keyed.setdefault(k, []) if k else loose).append(i)
    if len(keyed) <= 1:
        return [idx]
    return list(_attach(loose, keyed, S).values())


def group_semantic(df: pd.DataFrame, model: "SemanticModel", threshold: float | None = None) -> pd.DataFrame:
    from sklearn.cluster import AgglomerativeClustering
    df = df.copy().reset_index(drop=True)
    E = embed_for_clustering(df["text"].tolist(), model)
    S = cosine_similarity(E)
    thr = threshold if threshold is not None else SEM_THRESHOLD[model.kind]
    if len(df) == 1:
        raw = np.array([0])
    else:
        D = np.clip(1 - S, 0, 2)
        raw = AgglomerativeClustering(n_clusters=None, metric="precomputed", linkage="average",
                                      distance_threshold=thr).fit_predict(D)

    fam = {i: TOPICS[t]["family"] for i, t in enumerate(df.topic) if df.topic_how.iat[i] == "правило"}
    groups = []
    for c in np.unique(raw):
        idx = np.where(raw == c)[0].tolist()
        # предохранитель 1: правила уверенно говорят о разных темах → не смешиваем
        for a in _split_by(idx, lambda i: fam.get(i), S):
            # предохранитель 2: разные аудитории (или разные корпуса) → разные проблемы
            parts = _split_by(a, lambda i: df.room_x.iat[i], S)
            if len(parts) == 1 and not any(df.room_x.iat[i] for i in a):
                parts = _split_by(a, lambda i: df.building_x.iat[i], S)
            for b in parts:
                # предохранитель 3: в одной аудитории большая пауза → новый инцидент
                if any(df.room_x.iat[i] for i in b) and df.dt.iloc[b].notna().any():
                    b = sorted(b, key=lambda i: (pd.isna(df.dt.iat[i]), df.dt.iat[i] if pd.notna(df.dt.iat[i])
                                                 else pd.Timestamp.min))
                    cur, last = [], None
                    for i in b:
                        t = df.dt.iat[i]
                        if last is not None and pd.notna(t) and (t - last) > timedelta(hours=ROOM_GAP_H):
                            groups.append(cur)
                            cur = []
                        cur.append(i)
                        last = t if pd.notna(t) else last
                    groups.append(cur)
                else:
                    groups.append(b)

    df["group"], df["attached"], df["medoid"], df["cohesion"] = -1, False, False, np.nan
    for g, idx in enumerate(groups):
        df.loc[idx, "group"] = g
        sub = S[np.ix_(idx, idx)]
        df.at[idx[int(sub.mean(axis=1).argmax())], "medoid"] = True
        df.loc[idx, "cohesion"] = float(sub.mean())
        # тема группы = тема большинства уверенных (по правилам) сообщений; остальные наследуют её
        known = [df.topic.iat[i] for i in idx if df.topic_how.iat[i] == "правило"]
        topic = Counter(known).most_common(1)[0][0] if known else OTHER
        for i in idx:
            if df.topic.iat[i] != topic:
                df.at[i, "topic"] = topic
                df.at[i, "topic_how"] = "ИИ-группа" if topic != OTHER else "не распознано"
    df["family"] = [TOPICS[t]["family"] if t in TOPICS else OTHER for t in df.topic]
    return df


# ---------------------------------------------------------------------------
# Точка входа
# ---------------------------------------------------------------------------
@dataclass
class Result:
    messages: pd.DataFrame
    problems: pd.DataFrame
    model_kind: str
    seconds: float = 0.0
    stats: dict = field(default_factory=dict)


def analyze(appeals, departments=None, prefer_neural: bool = True, mode: str = "hybrid",
            threshold: float | None = None) -> Result:
    """mode="hybrid" (основной): правила дают тему там, где они уверены; ИИ относит сообщения без ключевых слов
        (kNN по смыслу, контекст «то же место и время»), находит новые темы, называет их и выбирает отдел.
    mode="semantic" (эксперимент): ИИ группирует всё по смыслу, правила — только предохранители
        (не смешивать разные темы, аудитории и инциденты). Имеет смысл с нейросетью; без неё хуже (см. README)."""
    import time
    t = time.perf_counter()
    df = load_appeals(appeals)
    deps = load_departments(departments)
    df = extract_details(df)
    model = SemanticModel(prefer_neural).fit(df["text"].tolist())
    df = classify_topics(df, model)
    df = group_semantic(df, model, threshold) if mode == "semantic" else group_messages(df, model)
    if "medoid" not in df:  # самое типичное обращение группы (для названия новых тем) и связность группы
        X = model.last_X
        X = X.toarray() if hasattr(X, "toarray") else np.asarray(X)
        df["medoid"], df["cohesion"] = False, np.nan
        for g, idx in df.groupby("group").groups.items():
            idx = list(idx)
            S = cosine_similarity(X[idx])
            df.at[idx[int(S.mean(axis=1).argmax())], "medoid"] = True
            df.loc[idx, "cohesion"] = float(S.mean())
    P = build_problems(df, deps)
    df["problem_no"] = df["group"].map(dict(zip(P.group, P.problem_no)))
    secs = time.perf_counter() - t
    stats = dict(
        messages=len(df), problems=len(P), multi=int((P["count"] > 1).sum()) if len(P) else 0,
        by_rule=int((df.topic_how == "правило").sum()),
        by_ml=int(df.topic_how.isin(["ML-модель", "ИИ-группа", "ИИ: то же место и время"]).sum()),
        unknown=int((df.topic == OTHER).sum()),
    )
    return Result(df, P, model.kind, secs, stats)
