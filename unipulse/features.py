"""
UniPulse — функции поверх карточек проблем:
  • стабильный ключ проблемы (номер карточки меняется при пересчёте, ключ — нет);
  • оценка влияния («≈ пар сорвано, ≈ людей затронуто»), всё на настраиваемых допущениях;
  • повторные инциденты (та же тема, то же место, новый всплеск);
  • статусы и эскалация («Передано» / «Решено» / «Отменено»);
  • утренняя сводка;
  • профиль обращений по часам.
"""
from datetime import datetime, timedelta

import pandas as pd

# Начало пар (90 мин). Типовая сетка; меняется здесь, если у вуза другая.
LESSON_STARTS = ["08:30", "10:10", "11:50", "13:50", "15:30", "17:10"]
LESSON_MIN = 90
PRIO_RANK = {"Высокий": 0, "Средний": 1, "Низкий": 2}


def problem_key(ids) -> str:
    """Ключ проблемы = самый ранний исходный ID (живые LIVE-… не сдвигают ключ)."""
    ids = list(ids)
    base = [i for i in ids if not str(i).startswith(("LIVE-", "PREVIEW"))]
    return min(base or ids)


# ---------------------------------------------------------------- влияние
def lessons_between(t0, t1) -> int:
    """Сколько пар пересекается с интервалом [t0, t1] (минимум одна)."""
    if pd.isna(t0) or pd.isna(t1):
        return 1
    n, day = 0, t0.normalize()
    while day <= t1.normalize():
        for s in LESSON_STARTS:
            h, m = map(int, s.split(":"))
            a = day + timedelta(hours=h, minutes=m)
            b = a + timedelta(minutes=LESSON_MIN)
            if a <= t1 and b >= t0:
                n += 1
        day += timedelta(days=1)
    return max(n, 1)


def _days(t0, t1) -> str:
    if pd.isna(t0) or pd.isna(t1):
        return ""
    h = (t1 - t0).total_seconds() / 3600
    if h < 1:
        return "< 1 ч"
    if h < 24:
        return f"≈ {h:.0f} ч"
    d = h / 24
    return f"≈ {d:.0f} дн."


def add_impact(P: pd.DataFrame, students_per_class=25, silent_ratio=3.0) -> pd.DataFrame:
    """Оценка влияния. Для проблем аудитории: пары × студентов в группе.
    Для остальных: авторы (обращения + голоса +1) × «молчаливых на одного пишущего»."""
    P = P.copy()
    lessons, people, text = [], [], []
    for _, p in P.iterrows():
        voices = int(p["count"] + p.get("votes", 0))
        room = str(p.place).startswith("ауд.")
        if room:
            L = lessons_between(p["first"], p["last"])
            n = max(L * students_per_class, voices)
            t = f"≈ {L} {'пара' if L == 1 else 'пары' if L < 5 else 'пар'} под угрозой · ≈ {n} студентов"
        else:
            L = 0
            n = int(round(voices * silent_ratio))
            t = f"≈ {n} человек затронуто"
        dur = _days(p["first"], p["last"])
        lessons.append(L)
        people.append(n)
        text.append(t + (f" · длится {dur}" if dur else ""))
    P["lessons"], P["people"], P["impact"] = lessons, people, text
    return P


# ---------------------------------------------------------------- повторы
def add_recurrence(P: pd.DataFrame) -> pd.DataFrame:
    """Та же тема и то же место, но отдельный (более поздний) инцидент → «повторный»."""
    P = P.copy()
    P["recurrence"] = ""
    # Только конкретная аудитория: «тот же корпус» слишком широк, чтобы говорить о повторе
    in_room = P.place.astype(str).str.startswith("ауд.")
    ok = in_room & P["first"].notna() & (P.topic != "other")   # «Прочее» слишком разнородно для повторов
    for (topic, place), g in P[ok].groupby(["topic", "place"]):
        if len(g) < 2:
            continue
        g = g.sort_values("first")
        prev = None
        for i, p in g.iterrows():
            if prev is not None and p["count"] >= 2 and (p["first"] - prev["last"]) >= timedelta(hours=24):
                gap = (p["first"] - prev["last"]).days
                P.at[i, "recurrence"] = (f"Повторный инцидент: та же проблема была {gap} дн. назад "
                                         f"(№ {prev.problem_no}). Возможно, прошлое решение не сработало.")
            prev = p
    return P


# ---------------------------------------------------------------- статусы и эскалация
STATUSES = ["Новая", "Назначена", "В работе", "Ожидает", "Решена", "Отклонена"]
OPEN_STATUSES = {"Назначена", "В работе", "Ожидает"}       # задача у исполнителя, но не закрыта
STATUS_HELP = ("Новая — никому не поручена · Назначена — есть ответственный · В работе — исполнитель занимается · "
               "Ожидает — нужна информация, запчасть, решение другого отдела · Решена · Отклонена — не проблема "
               "или не наша зона")


def add_status(P: pd.DataFrame, msgs: pd.DataFrame, tasks: dict, escalate_h=24, now=None) -> pd.DataFrame:
    """tasks: key -> {"status", "at", "assignee", "deadline", "comment", "history"}.
    Время — «время данных» (демо-время), чтобы эскалация работала на наборе."""
    P = P.copy()
    cols = {c: [] for c in ("status", "assignee", "deadline", "comment", "alert")}
    dt_by_no = msgs.groupby("problem_no")["dt"].apply(list).to_dict()
    for _, p in P.iterrows():
        t = tasks.get(p.key, {})
        status, at = t.get("status", "Новая"), t.get("at")
        deadline = t.get("deadline")
        alerts = []
        if at is not None:
            after = [x for x in dt_by_no.get(p.problem_no, []) if pd.notna(x) and x > at]
            late = [x for x in after if x > at + timedelta(hours=escalate_h)]
            if status == "Решена" and after:
                alerts.append(f"Проблема вернулась: {len(after)} новых обращ. после «Решена»")
            elif status in OPEN_STATUSES and late:
                alerts.append(f"Эскалация руководителю: не решено за {escalate_h} ч, пришло ещё {len(late)} обращ.")
        if deadline is not None and now is not None and status in OPEN_STATUSES and now.date() > deadline:
            alerts.append(f"Просрочено: срок был {deadline:%d.%m}")
        cols["status"].append(status)
        cols["assignee"].append(t.get("assignee", ""))
        cols["deadline"].append(deadline)
        cols["comment"].append(t.get("comment", ""))
        cols["alert"].append("; ".join(alerts))
    for c, v in cols.items():
        P[c] = v
    return P


# ---------------------------------------------------------------- утренняя сводка
def morning_brief(P: pd.DataFrame, msgs: pd.DataFrame, now=None) -> dict:
    """Сравнивает последние 24 ч с предыдущими 24 ч. «Затихли» ≠ «решены»: просто нет новых обращений 48 ч."""
    if msgs.dt.isna().all():
        return {}
    now = now or msgs.dt.max()
    d1, d2, d48 = now - timedelta(hours=24), now - timedelta(hours=48), now - timedelta(hours=48)
    m = msgs[msgs.problem_no.isin(P.problem_no)]   # только проблемы из переданного списка (без закрытых)
    last24 = m[m.dt > d1].groupby("problem_no").size()
    prev24 = m[(m.dt > d2) & (m.dt <= d1)].groupby("problem_no").size()

    new_all = P[(P["first"] > d1)]
    new = new_all[new_all["count"] >= 2].copy()   # одиночные сообщения — не «новая проблема», а сигнал
    new = new.assign(_r=new.priority.map(PRIO_RANK)).sort_values(["_r", "count"], ascending=[True, False])
    grow = []
    for no, n in last24.items():
        if no in set(new.problem_no):
            continue
        before = int(prev24.get(no, 0))
        if n >= 2 and n > before:
            grow.append((no, int(n), before))
    grow.sort(key=lambda x: -(x[1] - x[2]))
    quiet = P[(P["last"] <= d48) & (P["count"] >= 3) & (P.get("status", "Новая") != "Решено")]
    esc = P[P.get("alert", "") != ""] if "alert" in P else P.iloc[0:0]

    title = dict(zip(P.problem_no, P.label))
    lines = [f"Сводка UniPulse на {now:%d.%m %H:%M} (последние 24 ч)"]
    singles = len(new_all) - len(new)
    lines.append(f"Новых проблем (≥ 2 обращений): {len(new)}" +
                 (f" — главная: «{new.iloc[0].label}» ({new.iloc[0].place or 'место не указано'}, "
                  f"{new.iloc[0].priority.lower()} приоритет)" if len(new) else ""))
    if singles:
        lines.append(f"Одиночных новых сигналов: {singles} (ждут подтверждения другими обращениями)")
    lines.append(f"Растут: {len(grow)}" +
                 (" — " + "; ".join(f"№ {no} {title[no]}: +{n} за сутки" for no, n, _ in grow[:2]) if grow else ""))
    lines.append(f"Затихли (нет обращений 48 ч, не значит «решены»): {len(quiet)}")
    if "status" in P:
        work = P[P.status.isin(["Назначена", "В работе", "Ожидает"])]
        lines.append(f"У исполнителей: {len(work)} (в работе {int((work.status == 'В работе').sum())}, "
                     f"ожидают {int((work.status == 'Ожидает').sum())}); без ответственного среди групп "
                     f"от 3 обращений: {int(((P.status == 'Новая') & (P['count'] >= 3)).sum())}")
    if len(esc):
        lines.append(f"Требуют внимания руководителя (эскалация, просрочка, возврат): {len(esc)}")
    return dict(text="\n".join(lines), new=new, grow=grow, quiet=quiet, now=now)


# ---------------------------------------------------------------- профиль по часам
def hourly_profile(msgs: pd.DataFrame, P: pd.DataFrame, top=5) -> pd.DataFrame:
    sub_p = P.head(top)
    sub = msgs[msgs.problem_no.isin(sub_p.problem_no) & msgs.dt.notna()].copy()
    names = dict(zip(sub_p.problem_no, sub_p.problem_no.astype(str) + ". " + sub_p.label))
    sub["Проблема"] = sub.problem_no.map(names)
    sub["Час"] = sub.dt.dt.hour.map(lambda h: f"{h:02d}:00")
    return sub.pivot_table(index="Час", columns="Проблема", values="id", aggfunc="count").fillna(0)


def peak_hours(msgs: pd.DataFrame, problem_no) -> str:
    t = msgs[(msgs.problem_no == problem_no) & msgs.dt.notna()].dt
    if len(t) < 4:
        return ""
    lo, hi = t.dt.hour.quantile(0.15), t.dt.hour.quantile(0.85)
    lo, hi = int(lo), int(hi) + 1
    return f"Пик обращений: {lo:02d}:00–{hi:02d}:00"


def now_in_data(store, msgs: pd.DataFrame) -> datetime:
    """«Сейчас» в шкале данных (демо-время), чтобы статусы и эскалация работали на наборе."""
    if store.demo_clock and store.base_max_dt is not None:
        return pd.Timestamp(store.base_max_dt + (datetime.now() - store.started))
    return pd.Timestamp(datetime.now())
