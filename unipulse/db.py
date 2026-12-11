"""
UniPulse — база данных (SQLite, один файл data/unipulse.db, ничего устанавливать не нужно).

Таблицы:
  datasets      последний загруженный набор (CSV обращений и подразделений), чтобы пережить перезапуск
  appeals       все обращения: из файла (source='file') и с телефонов (source='live')
  tasks         поручение по проблеме: статус, ответственный, срок, комментарий
  task_history  журнал изменений поручений
  votes         «+1, у меня то же самое» с датой
  staff         справочник сотрудников по подразделениям

Ключ проблемы (problem_key) — самый ранний ID обращения в группе: он не меняется при пересчёте.
В продакшене тот же код переносится на PostgreSQL заменой подключения.
"""
import sqlite3
import threading
from datetime import date, datetime
from pathlib import Path

import pandas as pd

DB_FILE = Path(__file__).resolve().parent.parent / "data" / "unipulse.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    appeals_csv BLOB, departments_csv BLOB, loaded_at TEXT);
CREATE TABLE IF NOT EXISTS appeals (
    id TEXT PRIMARY KEY, datetime TEXT, text TEXT NOT NULL, building TEXT, room TEXT,
    source TEXT NOT NULL DEFAULT 'file', hidden INTEGER NOT NULL DEFAULT 0, received_at TEXT);
CREATE TABLE IF NOT EXISTS tasks (
    key TEXT PRIMARY KEY, title TEXT, status TEXT NOT NULL DEFAULT 'Новая', assignee TEXT DEFAULT '',
    deadline TEXT, comment TEXT DEFAULT '', status_at TEXT, updated_at TEXT);
CREATE TABLE IF NOT EXISTS task_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL, at TEXT NOT NULL, change TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS votes (
    id INTEGER PRIMARY KEY AUTOINCREMENT, key TEXT NOT NULL, at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS staff (
    id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL UNIQUE, department TEXT DEFAULT '',
    role TEXT DEFAULT '');
CREATE INDEX IF NOT EXISTS ix_appeals_source ON appeals(source);
CREATE INDEX IF NOT EXISTS ix_history_key ON task_history(key);
CREATE INDEX IF NOT EXISTS ix_votes_key ON votes(key);
"""

# Стартовый справочник: должности-заглушки (не реальные люди). Замените на сотрудников в интерфейсе.
DEFAULT_STAFF = [
    ("Дежурный сетевой инженер", "D12", "сеть, проекторы, компьютеры"),
    ("Администратор UComplex", "D11", "UComplex, электронные формы"),
    ("Мастер по ремонту", "D02", "свет, отопление, окна, мебель, сантехника"),
    ("Специалист по справкам", "D04", "справки, перевод, академический отпуск"),
    ("Диспетчер расписания", "D03", "расписание, аудитории, аттестация"),
    ("Комендант общежития", "D06", "общежитие"),
    ("Библиотекарь", "D07", "фонд, ЭБС"),
    ("Специалист по стипендиям", "D05", "стипендии, материальная помощь"),
]


def _ts(x) -> str | None:
    if x is None or (not isinstance(x, str) and pd.isna(x)):
        return None
    if isinstance(x, (datetime, pd.Timestamp)):
        return pd.Timestamp(x).strftime("%Y-%m-%d %H:%M:%S")
    if isinstance(x, date):
        return x.isoformat()
    return str(x)


class Database:
    def __init__(self, path: Path = DB_FILE):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        self.lock = threading.RLock()
        # одно соединение на процесс; доступ сериализуется блокировкой (экран + телефоны жюри)
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        with self.lock, self.con:
            self.con.executescript(SCHEMA)
            if self.con.execute("SELECT COUNT(*) FROM staff").fetchone()[0] == 0:
                self.con.executemany("INSERT INTO staff(name, department, role) VALUES (?,?,?)", DEFAULT_STAFF)

    def q(self, sql, args=()):
        with self.lock:
            return self.con.execute(sql, args).fetchall()

    def run(self, sql, args=()):
        with self.lock, self.con:
            return self.con.execute(sql, args)

    # --- набор данных --------------------------------------------------------
    def save_dataset(self, appeals_csv: bytes, departments_csv: bytes | None, rows: pd.DataFrame):
        with self.lock, self.con:
            self.con.execute("INSERT OR REPLACE INTO datasets(id, appeals_csv, departments_csv, loaded_at) "
                             "VALUES (1, ?, ?, ?)", (appeals_csv, departments_csv, _ts(datetime.now())))
            self.con.execute("DELETE FROM appeals WHERE source = 'file'")
            self.con.executemany(
                "INSERT OR REPLACE INTO appeals(id, datetime, text, building, room, source) VALUES (?,?,?,?,?,'file')",
                rows[["id", "datetime", "text", "building", "room"]].astype(str).values.tolist())

    def last_dataset(self):
        r = self.q("SELECT appeals_csv, departments_csv, loaded_at FROM datasets WHERE id = 1")
        return (bytes(r[0]["appeals_csv"]), bytes(r[0]["departments_csv"]) if r[0]["departments_csv"] else None,
                r[0]["loaded_at"]) if r else (None, None, None)

    # --- живые обращения -----------------------------------------------------
    def add_appeal(self, row: dict):
        self.run("INSERT INTO appeals(id, datetime, text, building, room, source, received_at) "
                 "VALUES (?,?,?,?,?,'live',?)",
                 (row["id"], row["datetime"], row["text"], row["building"], row["room"], _ts(datetime.now())))

    def live_appeals(self) -> list[dict]:
        return [dict(r) for r in self.q("SELECT id, datetime, text, building, room, hidden FROM appeals "
                                         "WHERE source = 'live' ORDER BY rowid")]

    def hide_appeal(self, mid: str):
        self.run("UPDATE appeals SET hidden = 1 WHERE id = ?", (mid,))

    def clear_live(self):
        with self.lock, self.con:
            self.con.execute("DELETE FROM appeals WHERE source = 'live'")
            self.con.execute("DELETE FROM votes")

    # --- голоса +1 -----------------------------------------------------------
    def add_vote(self, key: str, at):
        self.run("INSERT INTO votes(key, at) VALUES (?, ?)", (key, _ts(at)))

    def vote_counts(self) -> dict:
        return {r["key"]: r["n"] for r in self.q("SELECT key, COUNT(*) AS n FROM votes GROUP BY key")}

    # --- поручения -----------------------------------------------------------
    def save_task(self, key: str, t: dict, change: str, at):
        with self.lock, self.con:
            self.con.execute(
                "INSERT INTO tasks(key, title, status, assignee, deadline, comment, status_at, updated_at) "
                "VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(key) DO UPDATE SET title=excluded.title, "
                "status=excluded.status, assignee=excluded.assignee, deadline=excluded.deadline, "
                "comment=excluded.comment, status_at=excluded.status_at, updated_at=excluded.updated_at",
                (key, t.get("title", ""), t["status"], t.get("assignee", ""), _ts(t.get("deadline")),
                 t.get("comment", ""), _ts(t.get("at")), _ts(datetime.now())))
            self.con.execute("INSERT INTO task_history(key, at, change) VALUES (?,?,?)", (key, _ts(at), change))

    def load_tasks(self) -> dict:
        hist = {}
        for r in self.q("SELECT key, at, change FROM task_history ORDER BY id"):
            hist.setdefault(r["key"], []).append(f"{pd.Timestamp(r['at']):%d.%m %H:%M} — {r['change']}")
        out = {}
        for r in self.q("SELECT * FROM tasks"):
            out[r["key"]] = dict(
                title=r["title"] or "", status=r["status"], assignee=r["assignee"] or "",
                deadline=date.fromisoformat(r["deadline"][:10]) if r["deadline"] else None,
                comment=r["comment"] or "", at=pd.Timestamp(r["status_at"]) if r["status_at"] else None,
                history=hist.get(r["key"], []))
        return out

    # --- сотрудники ----------------------------------------------------------
    def staff(self) -> pd.DataFrame:
        return pd.DataFrame([dict(r) for r in self.q("SELECT name, department, role FROM staff ORDER BY department, name")],
                            columns=["name", "department", "role"])

    def replace_staff(self, df: pd.DataFrame):
        df = df.fillna("")
        df = df[df["name"].astype(str).str.strip() != ""].drop_duplicates("name")
        with self.lock, self.con:
            self.con.execute("DELETE FROM staff")
            self.con.executemany("INSERT INTO staff(name, department, role) VALUES (?,?,?)",
                                 df[["name", "department", "role"]].astype(str).values.tolist())

    # --- выгрузка --------------------------------------------------------------
    def stats(self) -> dict:
        n = lambda sql: self.q(sql)[0][0]
        return dict(appeals=n("SELECT COUNT(*) FROM appeals"), live=n("SELECT COUNT(*) FROM appeals WHERE source='live'"),
                    tasks=n("SELECT COUNT(*) FROM tasks"), history=n("SELECT COUNT(*) FROM task_history"),
                    votes=n("SELECT COUNT(*) FROM votes"), staff=n("SELECT COUNT(*) FROM staff"))

    def backup_bytes(self) -> bytes:
        """Копия всей базы одним файлом (для скачивания)."""
        tmp = self.path.with_suffix(".backup.db")
        with self.lock:
            dst = sqlite3.connect(tmp)
            self.con.backup(dst)
            dst.close()
        data = tmp.read_bytes()
        tmp.unlink(missing_ok=True)
        return data
