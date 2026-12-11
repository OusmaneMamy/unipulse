"""
UniPulse — «живая демонстрация»: приём обращений с телефонов жюри по QR-коду.

Хранилище общее для всех сессий Streamlit (экран ноутбука + телефоны жюри);
всё сохраняется в базе SQLite (data/unipulse.db) и переживает перезапуск.
"""
import io
import re
import threading
from datetime import datetime

import pandas as pd

from unipulse.db import Database
from unipulse.engine import load_appeals

COLS = ["id", "datetime", "text", "building", "room"]

# Грубый фильтр для демо: мат и откровенный мусор не попадают на экран
BAD_ROOTS = ["хуй", "хуе", "хуё", "пизд", "бля", "ебан", "ебат", "ёбан", "сука", "мудак", "гандон", "хер "]

EXAMPLES_JOIN = [
    "Розетка в 3-29 болтается, опасно",
    "Матпомощь в декабре когда подавать?",
]
EXAMPLE_NEW = "В спортзале не работает душ"


def validate(text: str) -> str | None:
    """Возвращает текст ошибки или None, если сообщение можно принять."""
    t = (text or "").strip()
    if len(t) < 8:
        return "Опишите проблему чуть подробнее (минимум 8 символов)."
    if len(t) > 300:
        return "Слишком длинно: максимум 300 символов."
    low = t.lower().replace("ё", "е") + " "
    if any(r.replace("ё", "е") in low for r in BAD_ROOTS):
        return "Сообщение не прошло модерацию."
    if not re.search(r"[а-яa-z]{3,}", low):
        return "Не похоже на описание проблемы."
    return None


class LiveStore:
    """Общее состояние (одно на процесс Streamlit). Всё, что нельзя потерять, лежит в SQLite (unipulse/db.py);
    здесь — быстрые копии в памяти и настройки демонстрации."""

    def __init__(self, db: Database | None = None):
        self.db = db or Database()
        self.lock = threading.Lock()
        self.enabled = False
        self.public_url = "http://localhost:8501"
        self.demo_clock = True          # штамп времени продолжает хронологию набора
        self.base_a: bytes | None = None
        self.base_d: bytes | None = None
        self.neural = False
        self.mode = "hybrid"
        self.base_max_dt = None
        self.started = datetime.now()
        self.version = 0
        rows = self.db.live_appeals()
        self.msgs: list[dict] = [{k: r[k] for k in COLS} for r in rows]
        self.hidden: set[str] = {r["id"] for r in rows if r["hidden"]}
        self.votes: dict[str, int] = self.db.vote_counts()      # ключ проблемы -> число «+1»
        self.statuses: dict[str, dict] = self.db.load_tasks()   # ключ проблемы -> поручение

    # --- база, на которой работает экран ---------------------------------
    def set_base(self, a_bytes, d_bytes, neural):
        if (a_bytes, d_bytes, neural) == (self.base_a, self.base_d, self.neural):
            return
        with self.lock:
            new_data = (a_bytes, d_bytes) != (self.base_a, self.base_d)
            self.base_a, self.base_d, self.neural = a_bytes, d_bytes, neural
            try:
                rows = load_appeals(io.BytesIO(a_bytes))
                dt = rows["dt"].max()
                self.base_max_dt = None if pd.isna(dt) else dt.to_pydatetime()
                if new_data:
                    self.db.save_dataset(a_bytes, d_bytes, rows)
            except Exception:
                self.base_max_dt = None
            self.version += 1

    # --- сообщения -----------------------------------------------------------
    def now(self) -> datetime:
        """«Сейчас» в демо = конец набора + сколько прошло с запуска демонстрации."""
        now = datetime.now()
        if self.demo_clock and self.base_max_dt is not None:
            now = self.base_max_dt + (now - self.started)
        return now

    def _stamp(self) -> str:
        return self.now().strftime("%Y-%m-%d %H:%M:%S")

    def add(self, text: str, building: str = "", room: str = "") -> str:
        with self.lock:
            nums = [int(m["id"].split("-")[1]) for m in self.msgs if re.fullmatch(r"LIVE-\d+", m["id"])]
            mid = f"LIVE-{max(nums, default=0) + 1:03d}"
            row = dict(id=mid, datetime=self._stamp(), text=text.strip(), building=building, room=room.strip())
            self.db.add_appeal(row)
            self.msgs.append(row)
            self.version += 1
            return mid

    def vote(self, key: str):
        with self.lock:
            self.db.add_vote(key, self.now())
            self.votes[key] = self.votes.get(key, 0) + 1
            self.version += 1

    def update_task(self, key: str, now, title: str = "", **changes):
        """Поручение по проблеме: статус, ответственный, срок, комментарий + журнал изменений (в базе)."""
        with self.lock:
            t = dict(self.statuses.get(key, {"status": "Новая", "assignee": "", "deadline": None,
                                              "comment": "", "history": []}))
            t["history"] = list(t.get("history", []))
            # назначили ответственного по новой проблеме → статус «Назначена»
            if changes.get("assignee") and t.get("status", "Новая") == "Новая" and changes.get("status") in (None,
                                                                                                           "Новая"):
                changes["status"] = "Назначена"
            diff = []
            names = {"status": "статус", "assignee": "ответственный", "deadline": "срок", "comment": "комментарий"}
            for k, v in changes.items():
                if v != t.get(k) and not (v in ("", None) and t.get(k) in ("", None)):
                    t[k] = v
                    diff.append(f"{names[k]}: {v:%d.%m}" if k == "deadline" and v else f"{names[k]}: {v or '—'}")
            if not diff:
                return False
            if "status" in changes and changes["status"] != self.statuses.get(key, {}).get("status"):
                t["at"] = now          # от этого момента считаем эскалацию
            t.setdefault("at", now)
            t["title"] = title or t.get("title", "")
            change = "; ".join(diff)
            t["history"].append(f"{now:%d.%m %H:%M} — " + change)
            self.db.save_task(key, t, change, now)
            self.statuses[key] = t
            self.version += 1
            return True

    def hide(self, mid: str):
        with self.lock:
            self.db.hide_appeal(mid)
            self.hidden.add(mid)
            self.version += 1

    def clear(self):
        with self.lock:
            self.db.clear_live()
            self.msgs, self.hidden, self.votes = [], set(), {}
            self.started = datetime.now()
            self.version += 1

    def visible(self) -> list[dict]:
        return [m for m in self.msgs if m["id"] not in self.hidden]

    def preview_row(self, text: str, room: str = "") -> dict:
        """Черновик обращения: анализируется, но не сохраняется (для проверки «уже известно?»)."""
        return dict(id="PREVIEW", datetime=self._stamp(), text=text.strip(), building="", room=room.strip())

    def combined_bytes(self, extra: dict | None = None) -> bytes | None:
        """База + живые сообщения (+ необязательный черновик) в одном CSV для движка."""
        if self.base_a is None:
            return None
        live = self.visible() + ([extra] if extra else [])
        if not live:
            return self.base_a
        base = load_appeals(io.BytesIO(self.base_a))[COLS]
        df = pd.concat([base, pd.DataFrame(live, columns=COLS)], ignore_index=True)
        return df.to_csv(index=False).encode("utf-8")


def qr_png(url: str) -> bytes:
    import qrcode
    img = qrcode.make(url, box_size=10, border=2)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def normalize_url(public_url: str) -> str:
    """«192.168.1.202» → «http://192.168.1.202:8501»: Safari иначе пробует https без порта."""
    u = public_url.strip().rstrip("/")
    if not re.match(r"^https?://", u):
        u = "http://" + u
    host = re.sub(r"^https?://", "", u).split("/")[0]
    is_local = re.match(r"^(\d{1,3}\.){3}\d{1,3}$", host) or host in ("localhost", "127.0.0.1")
    if is_local and ":" not in host:
        u = u.replace(host, host + ":8501", 1)
    return u


def form_url(public_url: str) -> str:
    return normalize_url(public_url) + "/?mode=form"
