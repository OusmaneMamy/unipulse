"""
UniPulse — интерфейс (Streamlit).
Запуск:  streamlit run app.py
"""
import io
from pathlib import Path

import pandas as pd
import streamlit as st

from unipulse.engine import analyze
from unipulse.features import (OPEN_STATUSES, STATUS_HELP, STATUSES, add_impact, add_recurrence, add_status, hourly_profile,
                               now_in_data, peak_hours, problem_key)
from unipulse import ui
from unipulse.live import EXAMPLE_NEW, EXAMPLES_JOIN, LiveStore, form_url, qr_png, validate

DATA = Path(__file__).parent / "data"
MANUAL_SEC_PER_MSG = 30  # оценка: прочитать, найти повторы, решить, кому передать
# Допущения для оценки влияния и эскалации (в наборе нет размера групп и расписания — поэтому везде «≈»)
PER_CLASS = 25    # студентов в группе
SILENT = 3.0      # «молчаливых» затронутых на одного написавшего
ESC_H = 24        # эскалация, если после «Передано» обращения идут дольше N часов
FORM_MODE = st.query_params.get("mode") == "form"

st.set_page_config(page_title="UniPulse — цифровой пульс университета", page_icon=None,
                   layout="centered" if FORM_MODE else "wide")
ui.inject()


@st.cache_resource
def get_store() -> LiveStore:
    """Одно хранилище на весь сервер: его видят и экран, и телефоны жюри."""
    return LiveStore()


@st.cache_data(show_spinner=False)
def run_analysis(a_bytes, d_bytes, neural, mode="hybrid"):
    a = io.BytesIO(a_bytes)
    d = io.BytesIO(d_bytes) if d_bytes else None
    res = analyze(a, d, prefer_neural=neural, mode=mode)
    return res.messages.drop(columns=[], errors="ignore"), res.problems, res.model_kind, res.seconds, res.stats


store = get_store()


@st.cache_data(show_spinner=False)
def dept_names(d_bytes) -> dict:
    """«D12» → «Отдел телекоммуникаций и технического обеспечения (D12)», если в файле есть название отдела."""
    if not d_bytes:
        return {}
    try:
        d = pd.read_csv(io.BytesIO(d_bytes), dtype=str).fillna("")
    except Exception:
        return {}
    idc = d.columns[0]
    namec = next((c for c in d.columns[1:] if "name" in c.lower() or "назван" in c.lower()), None)
    if not namec:
        return {}
    return {r[idc]: f"{r[namec]} ({r[idc]})" for _, r in d.iterrows() if r[idc] and r[namec]}


def dept_label(code: str, d_bytes) -> str:
    return dept_names(d_bytes).get(code, code)


# ---------------------------------------------------------------- страница для телефона (QR-код)
def _show_result(mid):
    """После сохранения: куда попало обращение."""
    msgs, P, *_ = run_analysis(store.combined_bytes(), store.base_d, store.neural, store.mode)
    row = msgs[msgs.id == mid]
    if row.empty:
        st.success("Спасибо! Обращение принято.")
        return
    p = P[P.problem_no == row.problem_no.iloc[0]].iloc[0]
    if p["count"] == 1:
        name = p.label if p.label.startswith("«") else f"«{p.label}»"
        st.success(f"**Новая проблема.** Система такого ещё не видела и создала карточку № {p.problem_no}: "
                   f"{name}.")
    else:
        st.success(f"Ваше обращение добавлено к проблеме **«{p.title}»**. "
                   f"Теперь по ней **{p['count']}** обращений.")
    st.markdown(f"**Передано:** {dept_label(p.department, store.base_d)}  \n**Приоритет:** {p.priority}")
    st.caption("Посмотрите на экран: карточка уже обновилась. Решение подтверждает сотрудник.")


def render_form():
    ss = st.session_state
    ui.phone_head()
    if not store.enabled or store.base_a is None:
        st.info("Приём обращений сейчас закрыт. Попросите команду включить живую демонстрацию.")
        return
    if ss.get("sent", 0) >= 5:
        st.success("Спасибо! В демо можно отправить до 5 обращений с одного телефона.")
        return

    # Шаг 2: черновик уже проверен — похожая проблема найдена, спрашиваем «+1 или другое?»
    pend = ss.get("pending")
    if pend:
        st.info(f"**Похоже, об этом уже сообщали:**  \n«{pend['title']}»  \n"
                f"{pend['count']} обращ.{' + ' + str(pend['votes']) + ' голосов' if pend['votes'] else ''} · "
                f"передано: {pend['department']}")
        st.caption(f"Ваш текст: «{pend['text']}»")
        a, b = st.columns(2)
        if a.button("+1, у меня то же самое", type="primary", width="stretch"):
            store.vote(pend["key"])
            ss.sent = ss.get("sent", 0) + 1
            ss.pending = None
            ss.done = f"Ваш голос учтён. Теперь по проблеме «{pend['label']}» " \
                      f"{pend['count'] + pend['votes'] + 1} сигналов. Повторное обращение не понадобилось."
            st.rerun()
        if b.button("Нет, это другое", width="stretch"):
            mid = store.add(pend["text"], room=pend["room"])
            ss.sent = ss.get("sent", 0) + 1
            ss.pending = None
            ss.done_mid = mid
            st.rerun()
        if st.button("Отмена", type="tertiary"):
            ss.pending = None
            st.rerun()
        return

    if ss.get("done"):
        st.success(ss.pop("done"))
    if ss.get("done_mid"):
        _show_result(ss.pop("done_mid"))

    # Шаг 1: ввод текста
    with st.form("appeal", clear_on_submit=True):
        text = st.text_area("Что случилось?", max_chars=300, placeholder=EXAMPLES_JOIN[1])
        room = st.text_input("Аудитория (необязательно)", placeholder="например, 3-21")
        sent = st.form_submit_button("Отправить", type="primary", width="stretch")
    if not sent:
        st.caption("Анонимно: имя и контакты не запрашиваются.")
        return
    err = validate(text)
    if err:
        st.error(err)
        return
    with st.spinner("ИИ ищет похожие обращения…"):
        msgs, P, *_ = run_analysis(store.combined_bytes(store.preview_row(text, room)), store.base_d, store.neural,
                                  store.mode)
    row = msgs[msgs.id == "PREVIEW"]
    p = P[P.problem_no == row.problem_no.iloc[0]].iloc[0] if not row.empty else None
    closed = p is not None and store.statuses.get(problem_key(p.ids), {}).get("status") in ("Решена", "Отклонена")
    # по закрытой проблеме «+1» не предлагаем: обращение сохраняется и возвращает проблему в работу
    if p is not None and p["count"] > 1 and not closed:
        key = problem_key(p.ids)
        ss.pending = dict(text=text, room=room, key=key, title=p.title, label=p.label,
                          count=int(p["count"]) - 1, votes=store.votes.get(key, 0),
                          department=dept_label(p.department, store.base_d))
        st.rerun()
    # ничего похожего — сразу сохраняем как новую проблему
    mid = store.add(text, room=room)
    ss.sent = ss.get("sent", 0) + 1
    _show_result(mid)


if FORM_MODE:
    render_form()
    st.stop()


hero_slot = st.empty()   # шапка заполняется после анализа (период, модель, число обращений)

# ---------------------------------------------------------------- загрузка
with st.sidebar:
    ui.sidebar_brand()
    st.header("1. Данные")
    up_a = st.file_uploader("Обращения (appeals.csv)", type=["csv", "txt"])
    up_d = st.file_uploader("Подразделения (departments.csv)", type=["csv", "txt"])
    saved_a, saved_d, saved_at = store.db.last_dataset()
    use_demo = st.checkbox("Использовать демо-набор", value=False,
                           help="Учебный набор из 339 обращений — только для тренировки, не для защиты.")
    if up_a is not None and up_d is None:
        st.warning("Загрузите и departments.csv: без него отделы подбираются по демо-справочнику.")
    if up_a is None and saved_a is not None and not use_demo:
        st.caption(f"Используется последний набор из базы (загружен {saved_at[:16]}).")
    st.header("2. Модель")
    neural = st.toggle("Нейросетевые эмбеддинги (если установлены)", value=True,
                       help="sentence-transformers. Без них — TF-IDF + лемматизация, работает офлайн.")
    mode_label = st.radio("Группировка", ["Гибрид: правила + ИИ (рекомендуется)", "Только ИИ по смыслу (эксперимент)"],
                          help="Гибрид: правила там, где уверены; ИИ — для сообщений без ключевых слов, новых тем, "
                               "названий и выбора отдела. «Только ИИ» имеет смысл с нейросетью — сравните compare.py.")
    mode = "semantic" if mode_label.startswith("Только") else "hybrid"
    run = st.button("Анализировать", type="primary", width="stretch")
    st.header("3. Живая демонстрация")
    store.enabled = st.toggle("Принимать обращения по QR-коду", value=store.enabled)
    store.public_url = st.text_input(
        "Публичный адрес приложения", value=store.public_url,
        help="Адрес, по которому телефоны жюри видят приложение. Туннель: "
             "cloudflared tunnel --url http://localhost:8501 (или ngrok http 8501).")
    store.demo_clock = st.toggle(
        "Время демо = продолжение набора", value=store.demo_clock,
        help="Новые обращения получают время сразу после последнего сообщения набора, "
             "чтобы попадать в текущие инциденты, а не открывать «завтрашние».")
    st.caption(f"Живых обращений: {len(store.visible())}")
    if st.button("Очистить живые обращения", width="stretch"):
        store.clear()


# Источник данных: загруженный файл → последний набор из базы → демо-набор
DEMO_A, DEMO_D = DATA / "appeals.csv", DATA / "departments.csv"
if up_a:
    a_bytes = up_a.getvalue()
elif use_demo:
    a_bytes = DEMO_A.read_bytes()
else:
    a_bytes = saved_a
if up_d:
    d_bytes = up_d.getvalue()
elif not use_demo and not up_a and saved_d:
    d_bytes = saved_d
else:
    d_bytes = DEMO_D.read_bytes() if DEMO_D.exists() else None

if a_bytes is None:
    with hero_slot.container():
        ui.hero(["данные не загружены", "база пуста"])
    ui.section("Начало работы", "данных пока нет")
    st.markdown("""<div class="card">
<b>1.</b> Слева в разделе «1. Данные» загрузите <b>appeals.csv</b> (обращения) и <b>departments.csv</b>
(подразделения).<br>
<b>2.</b> Анализ запустится сам: через пару секунд появятся проблемы, карточки и поручения.<br>
<b>3.</b> Для живой демонстрации включите приём по QR-коду в разделе «3».<br><br>
<span class="lbl">Данные сохраняются в базе и после перезапуска загружаются автоматически.</span>
</div>""", unsafe_allow_html=True)
    st.stop()

store.set_base(a_bytes, d_bytes, neural)
store.mode = mode
st.session_state.seen_version = store.version
all_bytes = store.combined_bytes() or a_bytes          # набор + живые обращения с телефонов
akey = (hash(all_bytes), hash(d_bytes), neural, mode)
base_key = (hash(a_bytes), hash(d_bytes), neural, mode)

if run or "res" not in st.session_state or st.session_state.get("key") != akey:
    with st.spinner("ИИ анализирует обращения…"):
        try:
            st.session_state.res = run_analysis(all_bytes, d_bytes, neural, mode)
            st.session_state.key = akey
            if st.session_state.get("base_key") != base_key:
                st.session_state.confirmed = {}
                st.session_state.base_key = base_key
        except Exception as e:
            st.error(f"Не удалось прочитать файл: {e}")
            st.stop()

msgs, P, kind, secs, stats = st.session_state.res
_dn = dept_names(d_bytes)
if _dn:   # показываем названия отделов вместо кодов
    P = P.assign(department=P.department.map(lambda x: _dn.get(x, x)))
if P.empty:
    st.warning("Обращений не найдено.")
    st.stop()

# Проблемы, в которые попали обращения с телефонов, помечаем меткой
live = store.visible()
live_ids = {m["id"] for m in live}
live_n = msgs[msgs.id.isin(live_ids)].groupby("problem_no").size()
P = P.assign(live_n=P.problem_no.map(live_n).fillna(0).astype(int))
P["title_disp"] = P.title.where(P.live_n == 0, "[с телефона] " + P.title)

# Стабильный ключ, голоса «+1», влияние, повторы, статусы
P["key"] = P.ids.apply(problem_key)
P["votes"] = P.key.map(store.votes).fillna(0).astype(int)
P = add_impact(P, PER_CLASS, SILENT)
P = add_recurrence(P)
NOW = now_in_data(store, msgs)
P = add_status(P, msgs, store.statuses, ESC_H, NOW)
for word, tag in [("вернулась", "[вернулась]"), ("Эскалация", "[эскалация]"), ("Просрочено", "[просрочено]")]:
    hit = P.alert.str.contains(word)
    P.loc[hit, "title_disp"] = tag + " " + P.loc[hit, "title_disp"]
# Закрытые (решённые / отклонённые) уходят из рабочих списков. Если после «Решена» пришли новые обращения,
# сигнал «вернулась» не пустой — проблема снова появляется в списке.
P["closed"] = P.status.isin(["Решена", "Отклонена"]) & (P.alert == "")
CLOSED = P[P.closed]
P.loc[P.recurrence != "", "title_disp"] = "[повтор] " + P.loc[P.recurrence != "", "title_disp"]

# ---------------------------------------------------------------- живая демонстрация
@st.fragment(run_every=3)
def live_watcher():
    """Каждые 3 с проверяет, не пришло ли новое обращение; если да — перерисовывает экран."""
    if store.version != st.session_state.get("seen_version"):
        st.rerun()


if store.enabled or live:
    live_watcher()

if len(live) > st.session_state.get("live_seen", len(live)):
    last = live[-1]
    hit = msgs[msgs.id == last["id"]]
    if not hit.empty:
        st.toast(f"Новое обращение → проблема № {int(hit.problem_no.iloc[0])}")
st.session_state.live_seen = len(live)

if store.enabled:
    with st.container(border=True):
        q, feed = st.columns([1, 2])
        url = form_url(store.public_url)
        q.image(qr_png(url), width=240)
        q.caption(f"Сканируйте и напишите о проблеме  \n`{url}`")
        if "localhost" in url or "127.0.0.1" in url:
            q.warning("Телефоны не откроют localhost: укажите адрес туннеля слева.")
        feed.markdown('<div class="up-live-title"><span class="up-dot"></span>Живая демонстрация</div>',
                      unsafe_allow_html=True)
        feed.caption("Например: «" + "», «".join(EXAMPLES_JOIN[:2]) + f"» или что-то новое: «{EXAMPLE_NEW}»")
        if not live:
            feed.info("Ждём первое обращение…")
        titles = dict(zip(P.problem_no, P.title))
        counts = dict(zip(P.problem_no, P["count"]))
        for m in reversed(live[-5:]):
            hit = msgs[msgs.id == m["id"]]
            if hit.empty:
                continue
            pno = int(hit.problem_no.iloc[0])
            new = " · новая проблема" if counts[pno] == 1 else f" · теперь {counts[pno]} обращ."
            r = feed.columns([6, 1])
            r[0].markdown(f'<div class="up-feed"><span class="t">{m["datetime"][11:16]}</span> «{m["text"]}»<br>'
                          f'→ № {pno} {titles[pno]}<b>{new}</b></div>', unsafe_allow_html=True)
            if r[1].button("Скрыть", key=f"hide_{m['id']}", help="Убрать с экрана (модерация)"):
                store.hide(m["id"])
                st.rerun()

# ---------------------------------------------------------------- шапка и сводка
period = (f"{msgs.dt.min():%d.%m} – {msgs.dt.max():%d.%m.%Y}" if msgs.dt.notna().any() else "период не указан")
with hero_slot.container():
    ui.hero([f"<b>{stats['messages']}</b> обращений", f"период {period}",
             f"модель: {'нейросеть' if kind == 'neural' else 'TF-IDF'}",
             "гибрид: правила + ИИ" if store.mode == "hybrid" else "только ИИ",
             "живой приём включён" if store.enabled else "живой приём выключен"])
c = st.columns(5)
c[0].metric("Обращений", stats["messages"])
c[1].metric("Открытых проблем", stats["problems"] - len(CLOSED),
            help=f"Всего выявлено {stats['problems']}, закрыто (решено или отклонено) {len(CLOSED)}")
c[2].metric("Групп из нескольких обращений", stats["multi"])
c[3].metric("Время анализа", f"{secs:.1f} с")
manual_min = stats["messages"] * MANUAL_SEC_PER_MSG / 60
c[4].metric("Экономия времени", f"≈ {manual_min:.0f} мин", help=f"Ручной разбор ≈ {MANUAL_SEC_PER_MSG} с на обращение")
st.caption(f"Модель смысла: **{'нейросеть (sentence-transformers)' if kind == 'neural' else 'TF-IDF + лемматизация'}** · "
           f"тема по правилам: {stats['by_rule']} · определено ИИ по смыслу: {stats['by_ml']} · "
           f"новые темы (сгруппированы ИИ): {stats['unknown']}")

# ---------------------------------------------------------------- фильтры
f = st.columns([2, 2, 1, 1.3, 1.3])
deps = sorted(P.department.unique())
sel_dep = f[0].multiselect("Подразделение", deps, placeholder="Все подразделения")
sel_pr = f[1].multiselect("Приоритет", ["Высокий", "Средний", "Низкий"], placeholder="Любой")
min_n = f[2].number_input("Мин. сообщений", 1, int(P["count"].max()), 1)
only_multi = f[3].toggle("Только группы", value=False)
show_closed = f[4].toggle(f"Закрытые ({len(CLOSED)})", value=False,
                          help="Решённые и отклонённые проблемы. По умолчанию скрыты из списков.")

V = P[P.closed] if show_closed else P[~P.closed]
if sel_dep:
    V = V[V.department.isin(sel_dep)]
if sel_pr:
    V = V[V.priority.isin(sel_pr)]
V = V[V["count"] >= min_n]
if only_multi:
    V = V[V["count"] > 1]

STAFF = store.db.staff()
# в списке выбора: справочник + те, кто уже назначен (если их удалили из справочника)
STAFF_OPTIONS = [""] + list(dict.fromkeys(list(STAFF.name) + [a for a in P.assignee if a]))

tab_over, tab_tasks, tab_cards, tab_dyn, tab_msgs = st.tabs(
    ["Обзор", "Поручения", "Карточки проблем", "Динамика", "Все обращения"])

with tab_over:
    show = V[["problem_no", "title_disp", "count", "votes", "impact", "span", "department", "priority",
              "status", "assignee"]].rename(columns={
        "problem_no": "№", "title_disp": "Проблема", "count": "Сообщения", "votes": "+1", "impact": "Влияние (≈)",
        "span": "Когда", "department": "Куда направить", "priority": "Приоритет", "status": "Статус",
        "assignee": "Ответственный"})
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={"Влияние (≈)": st.column_config.TextColumn(
                     "Влияние (≈)", help=f"Оценка, а не данные: ≈ {PER_CLASS} студентов в группе, "
                                         f"≈ {SILENT:g} затронутых на одного написавшего."),
                                "Сообщения": st.column_config.ProgressColumn(
                     "Сообщения", min_value=0, max_value=int(P["count"].max()), format="%d")})
    st.caption("Каждая проблема открывает исходные сообщения во вкладке «Карточки проблем».")

with tab_tasks:
    st.markdown("**Кому поручено и в каком состоянии.** Назначьте ответственного, срок и статус прямо в таблице — "
                "изменения сохраняются сразу и попадают в карточку, сводку и отчёт.")
    st.caption(STATUS_HELP)
    f1, f2, f3 = st.columns([1, 1.4, 1.6])
    people = sorted({a for a in P.assignee if a})
    who = f1.selectbox("Ответственный", ["Все"] + people)
    which = f2.selectbox("Показать", ["Открытые и новые (≥ 2 обращений)", "Только поручённые",
                                      "Все открытые", f"Закрытые ({len(CLOSED)})"])
    T = P[~P.closed]
    if which.startswith("Открытые"):
        T = T[(T.status.isin(OPEN_STATUSES)) | ((T.status == "Новая") & (T["count"] >= 2))]
    elif which.startswith("Только"):
        T = T[T.assignee != ""]
    elif which.startswith("Закрытые"):
        T = CLOSED     # здесь же можно вернуть проблему в работу, сменив статус
    if who != "Все":
        T = T[T.assignee == who]
    c = st.columns(5)
    c[0].metric("Без ответственного (≥ 2 обращ.)", int(((P.status == "Новая") & (P["count"] >= 2)).sum()))
    c[4].metric("Закрыто", len(CLOSED))
    c[1].metric("В работе", int((P.status == "В работе").sum()))
    c[2].metric("Ожидают", int((P.status == "Ожидает").sum()))
    c[3].metric("Требуют внимания", int((P.alert != "").sum()), help="Эскалация, просрочка или проблема вернулась")
    grid = T[["key", "problem_no", "title_disp", "count", "department", "priority", "assignee", "status",
              "deadline", "comment", "alert"]].reset_index(drop=True)
    grid["deadline"] = pd.to_datetime(grid["deadline"])
    edited = st.data_editor(
        grid, hide_index=True, width="stretch", key=f"tasks_{store.version}",
        disabled=["key", "problem_no", "title_disp", "count", "department", "priority", "alert"],
        column_order=["problem_no", "title_disp", "count", "department", "priority", "assignee", "status",
                      "deadline", "comment", "alert"],
        column_config={
            "problem_no": st.column_config.NumberColumn("№", width="small"),
            "title_disp": st.column_config.TextColumn("Проблема", width="large"),
            "count": st.column_config.NumberColumn("Обращ.", width="small"),
            "department": st.column_config.TextColumn("Отдел", width="small"),
            "priority": st.column_config.TextColumn("Приоритет", width="small"),
            "assignee": st.column_config.SelectboxColumn("Ответственный", options=STAFF_OPTIONS,
                                                         help="Сотрудник из справочника (ниже)"),
            "status": st.column_config.SelectboxColumn("Статус", options=STATUSES, required=True),
            "deadline": st.column_config.DateColumn("Срок", format="DD.MM.YYYY"),
            "comment": st.column_config.TextColumn("Комментарий"),
            "alert": st.column_config.TextColumn("Сигнал", width="medium"),
        })
    changed = False
    for (_, a), (_, b) in zip(grid.iterrows(), edited.iterrows()):
        ch = {}
        for col in ("assignee", "status", "comment"):
            if str(b[col] or "") != str(a[col] or ""):
                ch[col] = str(b[col] or "").strip()
        da = pd.Timestamp(a["deadline"]).date() if pd.notna(a["deadline"]) else None
        db = pd.Timestamp(b["deadline"]).date() if pd.notna(b["deadline"]) else None
        if db != da:
            ch["deadline"] = db
        if ch:
            changed |= store.update_task(a["key"], NOW, a["title_disp"], **ch)
    if changed:
        st.rerun()
    st.caption("Время в журнале — время данных (демо-время), чтобы эскалация работала на учебном наборе.")
    with st.expander(f"Справочник сотрудников ({len(STAFF)})"):
        st.caption("Хранится в базе. Добавляйте строки внизу таблицы, удаляйте — выделив строку. "
                   "Стартовый список — должности-заглушки, замените на реальных сотрудников.")
        staff_ed = st.data_editor(STAFF, num_rows="dynamic", hide_index=True, width="stretch",
                                  key=f"staff_{store.version}",
                                  column_config={"name": st.column_config.TextColumn("Сотрудник / должность",
                                                                                     required=True),
                                                 "department": st.column_config.TextColumn("Отдел"),
                                                 "role": st.column_config.TextColumn("Чем занимается")})
        if st.button("Сохранить справочник"):
            store.db.replace_staff(staff_ed)
            store.version += 1
            st.rerun()

with tab_cards:
    for _, p in V.iterrows():
        head = f"№{p.problem_no} · {p.title_disp} · {p['count']} сообщ. · {p.priority}"
        with st.expander(head, expanded=bool(p.problem_no <= 3)):
            left, right = st.columns([3, 2])
            ids = ", ".join("#" + i for i in p.ids[:15]) + (f" … ещё {len(p.ids) - 15}" if len(p.ids) > 15 else "")
            left.markdown(f"""<div class="card">
<div class="lbl">Карточка проблемы № {p.problem_no:02d}</div>
<h4>{p.title}</h4>
<b>Обращения:</b> {ids}<br>
<b>Масштаб:</b> {p.scale}{f" + {p.votes} голосов «+1»" if p.votes else ""}<br>
<b>Влияние (оценка):</b> {p.impact}<br>
{f"<b>{peak_hours(msgs, p.problem_no)}</b><br>" if peak_hours(msgs, p.problem_no) else ""}
<b>Почему связаны:</b> {p.why}<br>
<b>Приоритет:</b> <span class="pill prio-{p.priority}">{p.priority}</span>
</div>""", unsafe_allow_html=True)
            right.markdown(f"""<div class="rec">
<div class="lbl">Рекомендация</div>
<h4>Передать: {p.department}</h4>
{p.rec}<br><br><small>Причина не подтверждена. Решение подтверждает сотрудник.</small>
</div>""", unsafe_allow_html=True)
            if p.recurrence:
                left.warning(p.recurrence)
            if p.alert:
                left.error(p.alert)
            task = store.statuses.get(p.key, {})
            with right.form(f"task_{p.key}_{store.version}", border=True):
                st.markdown("**Поручение**")
                who_in = st.selectbox("Ответственный сотрудник", STAFF_OPTIONS,
                                      index=STAFF_OPTIONS.index(p.assignee) if p.assignee in STAFF_OPTIONS else 0,
                                      format_func=lambda x: x or "— не назначен —")
                st_in = st.selectbox("Статус", STATUSES, index=STATUSES.index(p.status), help=STATUS_HELP)
                dl_in = st.date_input("Срок", value=p.deadline, format="DD.MM.YYYY")
                cm_in = st.text_input("Комментарий", value=p.comment, placeholder="что сделано / чего ждём")
                if st.form_submit_button("Сохранить", type="primary", width="stretch"):
                    if store.update_task(p.key, NOW, p.title, assignee=who_in.strip(), status=st_in,
                                         deadline=dl_in, comment=cm_in.strip()):
                        st.rerun()
            if task.get("history"):
                right.caption("Журнал: " + " | ".join(task["history"][-4:]))
            key = f"conf_{p.problem_no}"
            st.session_state.confirmed[p.problem_no] = right.checkbox("Подтверждено сотрудником", key=key,
                                                                      value=st.session_state.confirmed.get(p.problem_no, False))
            src = msgs[msgs.problem_no == p.problem_no][["id", "datetime", "text", "room_x", "building_x",
                                                         "topic_how", "similar_to"]]
            st.dataframe(src.rename(columns={"id": "ID", "datetime": "Время", "text": "Текст", "room_x": "Ауд.",
                                             "building_x": "Корпус", "topic_how": "Как определена тема",
                                             "similar_to": "Похоже на #"}),
                         hide_index=True, width="stretch")

with tab_dyn:
    if msgs.dt.notna().any():
        top = V.head(6)
        sub = msgs[msgs.problem_no.isin(top.problem_no)].copy()
        names = dict(zip(top.problem_no, top.problem_no.astype(str) + ". " + top.label))
        sub["Проблема"] = sub.problem_no.map(names)
        sub["День"] = sub.dt.dt.strftime("%m-%d %a")
        pivot = sub.pivot_table(index="День", columns="Проблема", values="id", aggfunc="count").fillna(0)
        st.subheader("Обращения по дням — топ-6 проблем")
        st.bar_chart(pivot)
        st.subheader("Профиль по часам — топ-5 проблем")
        st.caption("Когда приходят жалобы. На нескольких неделях данных этот же график становится прогнозом пика.")
        st.bar_chart(hourly_profile(msgs, V))
        by_dep = V.groupby("department")["count"].sum().sort_values(ascending=False)
        st.subheader("Нагрузка на подразделения")
        st.bar_chart(by_dep)
    else:
        st.info("В данных нет даты и времени.")

with tab_msgs:
    st.dataframe(msgs[["id", "datetime", "text", "topic", "topic_how", "room_x", "building_x", "problem_no"]],
                 hide_index=True, width="stretch")

# ---------------------------------------------------------------- экспорт
st.divider()
rep = P.copy()
rep["ids"] = rep.ids.apply(lambda x: ", ".join(x))
rep["confirmed"] = rep.problem_no.map(st.session_state.confirmed).fillna(False)
rep["history"] = rep.key.map(lambda k: " | ".join(store.statuses.get(k, {}).get("history", [])))
rep = rep[["problem_no", "title", "count", "votes", "impact", "scale", "span", "department", "priority", "status",
           "assignee", "deadline", "comment", "alert", "recurrence", "why", "rec", "ids", "confirmed", "history"]]
rep.columns = ["№", "Проблема", "Сообщений", "Голосов +1", "Влияние (оценка)", "Масштаб", "Когда", "Куда направить",
               "Приоритет", "Статус", "Ответственный", "Срок", "Комментарий", "Сигнал", "Повтор", "Почему связаны",
               "Рекомендация", "ID обращений", "Подтверждено", "Журнал"]
e = st.columns(3)
e[0].download_button("Скачать отчёт (CSV)", rep.to_csv(index=False).encode("utf-8-sig"), "unipulse_report.csv",
                     "text/csv", width="stretch")
try:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        rep.to_excel(xw, sheet_name="Проблемы", index=False)
        msgs[["id", "datetime", "text", "topic", "problem_no"]].to_excel(xw, sheet_name="Обращения", index=False)
    e[1].download_button("Скачать отчёт (Excel)", buf.getvalue(), "unipulse_report.xlsx", width="stretch")
except Exception:
    pass
dbs = store.db.stats()
e[2].download_button("Скачать базу данных (.db)", store.db.backup_bytes(), "unipulse.db", width="stretch",
                     help=f"SQLite: {dbs['appeals']} обращений ({dbs['live']} с телефонов), {dbs['tasks']} поручений, "
                          f"{dbs['history']} записей журнала, {dbs['votes']} голосов +1, {dbs['staff']} сотрудников")
