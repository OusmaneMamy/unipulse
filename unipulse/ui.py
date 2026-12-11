"""
UniPulse — оформление интерфейса (CSS и HTML-блоки).

Цвета:  тёмно-синий #0B2545 (основной) · бирюзовый #12B5A5 (акцент «пульса») · фон #F4F7FB.
Шрифт:  Manrope (если нет интернета — системный шрифт, интерфейс не ломается).
Чтобы поменять палитру, достаточно переменных в :root ниже и .streamlit/config.toml.
"""
import streamlit as st

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
  --navy: #0B2545; --navy-2: #13315C; --teal: #12B5A5; --teal-soft: #E6F7F5;
  --bg: #F4F7FB; --card: #FFFFFF; --line: #E3E8EF; --muted: #64748B; --ink: #0F172A;
  --red: #C2362B; --red-soft: #FDECEA; --amber: #B45309; --amber-soft: #FEF3E2; --grey-soft: #EEF2F6;
  --radius: 14px; --shadow: 0 1px 2px rgba(15,23,42,.04), 0 6px 18px rgba(15,23,42,.06);
}
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {
  font-family: 'Manrope', -apple-system, 'Segoe UI', Roboto, Arial, sans-serif !important;
}
[data-testid="stAppViewContainer"] { background: var(--bg); }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }

/* ---------- шапка ---------- */
.up-hero {
  position: relative; overflow: hidden; border-radius: 20px; padding: 26px 32px 22px;
  background: linear-gradient(120deg, var(--navy) 0%, var(--navy-2) 60%, #1B4B7A 100%);
  color: #fff; box-shadow: var(--shadow); margin-bottom: 18px;
}
.up-hero .brand { display: flex; align-items: center; gap: 14px; }
.up-hero .logo {
  width: 44px; height: 44px; border-radius: 12px; background: rgba(255,255,255,.12);
  display: grid; place-items: center; border: 1px solid rgba(255,255,255,.18);
}
.up-hero h1 { color: #fff; font-size: 2rem; font-weight: 800; letter-spacing: -.02em; margin: 0; padding: 0; }
.up-hero .sub { color: #C9D6E8; font-size: 1rem; margin-top: 6px; max-width: 570px; position: relative; z-index: 1; }
.up-hero .chips { margin-top: 16px; display: flex; gap: 8px; flex-wrap: wrap; position: relative; z-index: 1; }
.up-hero .chip {
  font-size: .78rem; font-weight: 600; padding: 5px 11px; border-radius: 999px;
  background: rgba(11,37,69,.72); border: 1px solid rgba(255,255,255,.18); color: #E7EEF8;
}
.up-hero .chip b { color: var(--teal); }
.up-hero svg.ecg { position: absolute; right: 24px; top: 34px; width: 320px; height: 92px; opacity: .85; }
.up-hero svg.ecg path {
  fill: none; stroke: var(--teal); stroke-width: 2.4; stroke-linecap: round; stroke-linejoin: round;
  stroke-dasharray: 1200; stroke-dashoffset: 1200; animation: draw 3.2s ease-out forwards;
  filter: drop-shadow(0 0 6px rgba(18,181,165,.55));
}
@keyframes draw { to { stroke-dashoffset: 0; } }
@media (max-width: 1250px) { .up-hero svg.ecg { width: 240px; opacity: .45; } }
@media (max-width: 900px) { .up-hero svg.ecg { display: none; } }

/* ---------- метрики ---------- */
[data-testid="stMetric"] {
  background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 14px 18px 12px; box-shadow: var(--shadow); position: relative;
}
[data-testid="stMetric"]::before {
  content: ""; position: absolute; left: 0; top: 14px; bottom: 14px; width: 3px; border-radius: 3px;
  background: var(--teal);
}
[data-testid="stMetricLabel"] p { color: var(--muted) !important; font-size: .82rem !important; font-weight: 600;
  white-space: normal !important; }
[data-testid="stMetricLabel"] div { overflow: visible !important; }
[data-testid="stMetricValue"] { color: var(--navy); font-weight: 800; font-size: 1.6rem; }
[data-testid="stMetricValue"] div { overflow: visible !important; text-overflow: clip !important; }

/* ---------- вкладки ---------- */
.stTabs [data-baseweb="tab-list"], [data-testid="stTabs"] [role="tablist"] {
  gap: 6px !important; background: var(--card) !important; padding: 6px !important; border-radius: 12px;
  border: 1px solid var(--line); box-shadow: var(--shadow); width: fit-content;
}
.stTabs [data-baseweb="tab"], [data-testid="stTabs"] [role="tab"] {
  height: 40px !important; padding: 0 18px !important; border-radius: 9px !important; font-weight: 600;
  color: var(--muted); background: transparent;
}
.stTabs [data-baseweb="tab"] p, [data-testid="stTabs"] [role="tab"] p { font-weight: 700; font-size: .92rem; }
[data-testid="stTabs"] [role="tab"][aria-selected="true"] p { color: #fff !important; }
.stTabs [aria-selected="true"] { background: var(--navy) !important; color: #fff !important; }
.stTabs [data-baseweb="tab-highlight"], .stTabs [data-baseweb="tab-border"] { display: none; }
.stTabs [data-baseweb="tab-panel"] { padding-top: 18px; }

/* ---------- раскрывающиеся карточки, контейнеры ---------- */
[data-testid="stExpander"] details {
  background: var(--card); border: 1px solid var(--line) !important; border-radius: var(--radius) !important;
  box-shadow: var(--shadow);
}
[data-testid="stExpander"] summary { font-weight: 600; color: var(--ink); padding-top: 12px; padding-bottom: 12px; }
[data-testid="stExpander"] summary:hover { color: var(--navy-2); }
[data-testid="stVerticalBlockBorderWrapper"] { border-radius: var(--radius); }
[data-testid="stDataFrame"], [data-testid="stDataEditor"] {
  border: 1px solid var(--line); border-radius: 12px; overflow: hidden; background: var(--card);
}

/* ---------- кнопки и поля ---------- */
.stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
  border-radius: 10px; font-weight: 700; border: 1px solid var(--line); transition: all .15s ease;
}
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {
  background: var(--navy) !important; border-color: var(--navy) !important; color: #fff !important;
}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background: var(--teal) !important; border-color: var(--teal) !important;
}
.stDownloadButton > button:hover, .stButton > button:hover { border-color: var(--teal); color: var(--navy); }

/* ---------- боковая панель ---------- */
[data-testid="stSidebar"] { background: #fff; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] h2 {
  font-size: .78rem !important; text-transform: uppercase; letter-spacing: .08em; color: var(--muted) !important;
  font-weight: 700 !important; margin-top: 1.1rem; padding-bottom: 2px; border-bottom: 1px solid var(--line);
}
.up-side-brand { display: flex; align-items: center; gap: 10px; font-weight: 800; color: var(--navy);
  font-size: 1.15rem; margin: 2px 0 6px; }

/* ---------- карточка проблемы ---------- */
.card { background: var(--card); border: 1px solid var(--line); border-radius: var(--radius);
  padding: 18px 22px; margin-bottom: 8px; line-height: 1.65; }
.card h4 { margin: 4px 0 12px 0; color: var(--navy); font-weight: 800; font-size: 1.15rem; }
.card b { color: #334155; font-weight: 700; }
.lbl { color: var(--muted); font-size: .72rem; font-weight: 700; text-transform: uppercase; letter-spacing: .08em; }
.rec { background: linear-gradient(180deg, var(--teal-soft), #F3FBFA); border: 1px solid #C8EDE8;
  border-radius: var(--radius); padding: 16px 20px; line-height: 1.6; }
.rec h4 { margin: 4px 0 8px; color: var(--navy); font-weight: 800; font-size: 1.05rem; }
.rec small { color: var(--muted); }
.pill { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 700; }
.prio-Высокий { background: var(--red-soft); color: var(--red); }
.prio-Средний { background: var(--amber-soft); color: var(--amber); }
.prio-Низкий  { background: var(--grey-soft); color: #475467; }
.tag { display: inline-block; padding: 2px 9px; border-radius: 6px; font-size: .74rem; font-weight: 700;
  background: var(--grey-soft); color: #334155; margin-right: 6px; }

/* ---------- заголовки разделов ---------- */
.up-section { display: flex; align-items: baseline; gap: 10px; margin: 6px 0 10px; }
.up-section h3 { margin: 0; color: var(--navy); font-weight: 800; font-size: 1.25rem; }
.up-section span { color: var(--muted); font-size: .9rem; }
h3, h4 { color: var(--navy); }

/* ---------- живая демонстрация ---------- */
.up-live-title { display: flex; align-items: center; gap: 10px; font-weight: 800; color: var(--navy); font-size: 1.1rem; }
.up-dot { width: 10px; height: 10px; border-radius: 50%; background: var(--teal); box-shadow: 0 0 0 0 rgba(18,181,165,.6);
  animation: ping 1.6s infinite; }
@keyframes ping { 0% { box-shadow: 0 0 0 0 rgba(18,181,165,.55); } 80%,100% { box-shadow: 0 0 0 12px rgba(18,181,165,0); } }
.up-feed { border-left: 3px solid var(--teal); padding: 6px 12px; margin: 6px 0; background: #FAFCFE; border-radius: 0 10px 10px 0; }
.up-feed .t { color: var(--muted); font-size: .8rem; font-weight: 700; }

/* ---------- форма на телефоне ---------- */
.up-phone-head { text-align: center; padding: 22px 16px 10px; }
.up-phone-head .logo { width: 52px; height: 52px; margin: 0 auto 10px; border-radius: 14px; background: var(--navy);
  display: grid; place-items: center; }
.up-phone-head h2 { color: var(--navy); font-weight: 800; margin: 0; font-size: 1.6rem; }
.up-phone-head p { color: var(--muted); margin: 6px 0 0; }

#MainMenu, footer, [data-testid="stDecoration"] { visibility: hidden; height: 0; }
</style>
"""

LOGO = """<svg width="26" height="26" viewBox="0 0 26 26" fill="none" xmlns="http://www.w3.org/2000/svg">
<path d="M2 14h5l2.5-6 4 12 3-9 1.8 3H24" stroke="#12B5A5" stroke-width="2.4" stroke-linecap="round"
 stroke-linejoin="round"/></svg>"""

ECG = """<svg class="ecg" viewBox="0 0 520 110" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
<path d="M0 70 H90 L104 70 L112 52 L120 70 H170 L182 70 L192 18 L204 100 L214 56 L222 70 H290 L300 62 L310 70
 H360 L372 70 L382 28 L394 96 L404 60 L412 70 H520"/></svg>"""


def inject():
    st.markdown(CSS, unsafe_allow_html=True)


def hero(chips: list[str]):
    chips_html = "".join(f'<span class="chip">{c}</span>' for c in chips)
    st.markdown(f"""
<div class="up-hero">
  {ECG}
  <div class="brand"><div class="logo">{LOGO}</div><h1>UniPulse</h1></div>
  <div class="sub">Цифровой пульс университета: ИИ объединяет обращения студентов и сотрудников в общие проблемы,
  объясняет связь и подсказывает, кому передать.</div>
  <div class="chips">{chips_html}</div>
</div>""", unsafe_allow_html=True)


def sidebar_brand():
    st.markdown(f'<div class="up-side-brand">{LOGO} UniPulse</div>', unsafe_allow_html=True)


def section(title: str, note: str = ""):
    st.markdown(f'<div class="up-section"><h3>{title}</h3><span>{note}</span></div>', unsafe_allow_html=True)


def phone_head():
    st.markdown(f"""
<div class="up-phone-head">
  <div class="logo">{LOGO}</div>
  <h2>UniPulse</h2>
  <p>Сообщите о проблеме в университете. ИИ проверит, не сообщали ли о ней раньше, и покажет, кому её передадут.</p>
</div>""", unsafe_allow_html=True)
