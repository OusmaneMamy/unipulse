"""
Разметка официального набора кейса (UniPulse_CHGU_appeals_v2.csv) для evaluate.py.

Разметка сделана вручную по прочтению всех 500 обращений и записана правилами,
чтобы её можно было проверить и оспорить. Это НЕ часть движка: движок эти правила не видит.
Всё, что не попало ни в одну проблему, — одиночное обращение (single_*).

  python data/official/make_truth.py путь/к/appeals.csv  ->  data/official/ground_truth.csv
"""
import re
import sys
from pathlib import Path

import pandas as pd


def has(t, *pats):
    return any(re.search(p, t) for p in pats)


def label(t: str, day: str) -> str:
    t = t.lower().replace("ё", "е")
    # одиночные «ловушки», похожие на крупные проблемы
    if has(t, r"закончилось позже", r"клавиатура", r"сбилось системное время", r"bluetooth", r"флешка",
           r"пропал звук", r"мышь", r"жалюзи", r"кромка", r"ручка двери", r"урна", r"велопарковк",
           r"тезисы на английском", r"программу завтрашнего", r"ссылки на дистанционное", r"фамилия преподавателя",
           r"опечатка", r"год издания", r"эконометрик", r"сертификате", r"кулер", r"сканер", r"рабочую программу",
           r"напоминания о сроках", r"копию приказа", r"задолженности", r"образец заявления о восстановлении",
           r"контактные данные", r"порядок оформления социальной", r"не хватает мест для одной группы",
           r"закрепить доску", r"плохо закрывается дверь", r"трещина", r"состав одного блюда",
           r"не горит одна лампа", r"забыл пароль", r"после смены телефона", r"каталог студенческих проектов",
           r"указатели номеров", r"принимают по вопросам материальной", r"перегорела одна лампа над доской"):
        return "single"
    if has(t, r"календар", r"дедлайны конкурсов", r"конкурсах разбросаны", r"в одном месте"):
        return "events_calendar"
    if has(t, r"тезис", r"дата подачи", r"дедлайн научного", r"в новости 5", r"сроки подачи"):
        return "thesis_deadline"
    if has(t, r"семинар", r"подтверждени\w* участия", r"уведомление не пришло"):
        return "seminar_confirmation"
    if has(t, r"конференц", r"регистрац", r"отправка заявки", r"заявку на конференц"):
        return "conference_form"
    if has(t, r"академ"):
        return "academic_leave"
    if has(t, r"перевод", r"перевест", r"перечень документов", r"требования к заявлению", r"дополнительные документы"):
        return "transfer_procedure"
    if has(t, r"справк"):
        if has(t, r"1 декабря", r"01\.12", r"успеваемост", r"оценк"):
            return "certificates_0112"
        return "certificates_2011"
    if has(t, r"стипенди", r"поступления за ноябрь", r"нет поступления"):
        return "scholarship_november"
    if has(t, r"материальн", r"матпомощ", r"приеме заявлений на помощь"):
        return "financial_aid_december"
    if has(t, r"лан[ьи]?\b", r"\bлань", r"эбс", r"электронным учебникам"):
        return "lan_remote_access" if day >= "2026-12-04" else "lan_statistics_book"
    if has(t, r"книг", r"вернул учебник", r"возврат"):
        return "library_returns"
    if has(t, r"баз\w* данных", r"\bбд\b", r"би-21", r"методичк"):
        return "db_lab_materials"
    if has(t, r"би-31", r"бизнес-информатик", r"зачет", r"аттестац"):
        return "exam_conflict_bi31"
    if has(t, r"эк-21", r"два расписания", r"стенд", r"первая пара в 9"):
        return "schedule_time_ek21"
    if has(t, r"303", r"310", r"номер кабинета на сайте", r"старая аудитория"):
        return "room_change_303"
    if has(t, r"2-05", r"две пары", r"аудитория уже занята", r"две разные дисциплины", r"конфликт аудиторий",
           r"сразу две группы", r"один кабинет"):
        return "room_conflict_205"
    if has(t, r"столов(ая|ой|ую)", r"дождались обеда", r"большой перемене", r"очеред"):
        return "canteen_queue"
    if has(t, r"терминал", r"оплат", r"карт"):
        return "canteen_payment"
    if has(t, r"общежит", r"на яшина", r"душ", r"коридор"):
        if has(t, r"горяч", r"душ", r"теплая", r"холодная"):
            return "dorm_hot_water"
        if has(t, r"свет", r"ламп", r"темно", r"освещени"):
            return "dorm_corridor_light"
    if has(t, r"заряд", r"заряжать", r"розетки для студентов"):
        return "charging_points"
    if has(t, r"3-29", r"розетк"):
        return "socket_329"
    if has(t, r"санузл", r"\bкран", r"помыть руки", r"водоснабжени"):
        return "water_toilet_bldg1"
    if has(t, r"капает", r"потол", r"течет сверху", r"лужа"):
        return "leak_bldg1"
    if has(t, r"2-17"):
        return "window_217"
    if has(t, r"\b118\b"):
        return "chairs_118"
    if has(t, r"\b205\b", r"системный блок"):
        return "pc_205"
    if has(t, r"3-42", r"изображения нет"):
        return "projector_342"
    if has(t, r"2-15"):
        return "projector_215"
    if has(t, r"2-08", r"редактор", r"\bide\b", r"среда разработки", r"программа для практики"):
        return "ide_208"
    if has(t, r"\b214\b", r"загрузки обрываются", r"обрывов", r"то есть то нет"):
        return "internet_214"
    if has(t, r"\b210\b", r"на доске почти ничего"):
        return "lights_210"
    if has(t, r"3-21", r"этой аудитории"):
        if has(t, r"холод", r"отоплен", r"радиатор", r"батаре", r"куртк"):
            return "heating_321"
        return "internet_321_dec08" if day >= "2026-12-08" else "internet_321_dec02"
    if has(t, r"куртк"):
        return "heating_321"
    if has(t, r"войти", r"зайти", r"вход", r"не пускает", r"авторизац"):
        return "ucomplex_login"
    if has(t, r"материал", r"файл", r"ссылка на учебный"):
        return "ucomplex_materials"
    if has(t, r"мест\w* для", r"свободное место", r"тихие места", r"зону для подготовки", r"учебным помещениям"):
        return "study_spaces"
    return "single"


# Ожидаемый исполнитель (department_id из departments.csv). «A|B» — допустимы оба (зона ответственности общая).
DEPT = {
    "certificates_2011": "D04", "certificates_0112": "D04", "transfer_procedure": "D04", "academic_leave": "D04",
    "internet_321_dec02": "D12", "internet_321_dec08": "D12", "internet_214": "D12", "pc_205": "D12",
    "projector_215": "D12", "projector_342": "D12", "ide_208": "D11|D12",
    "ucomplex_login": "D11", "ucomplex_materials": "D11",
    "scholarship_november": "D13|D05", "financial_aid_december": "D05",
    "canteen_queue": "D09", "canteen_payment": "D09",
    "conference_form": "D08|D11", "seminar_confirmation": "D08", "thesis_deadline": "D08",
    "db_lab_materials": "D03", "exam_conflict_bi31": "D03", "room_conflict_205": "D03", "room_change_303": "D03",
    "schedule_time_ek21": "D03",
    "lights_210": "D02", "socket_329": "D02", "heating_321": "D02", "water_toilet_bldg1": "D02",
    "leak_bldg1": "D02", "window_217": "D02", "chairs_118": "D02",
    "library_returns": "D07", "lan_statistics_book": "D07", "lan_remote_access": "D07",
    "dorm_hot_water": "D06", "dorm_corridor_light": "D06",
    "charging_points": "D10", "study_spaces": "D10", "events_calendar": "D10",
}


if __name__ == "__main__":
    src = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "appeals.csv"
    df = pd.read_csv(src, dtype=str)
    out = pd.DataFrame({"id": df["appeal_id"],
                        "problem_id": [label(t, d[:10]) for t, d in zip(df["text"], df["created_at"])]})
    out["department"] = out.problem_id.map(DEPT).fillna("")
    out.loc[out.problem_id == "single", "problem_id"] = "single_" + out.id
    out.to_csv(Path(__file__).parent / "ground_truth.csv", index=False)
    vc = out.problem_id[~out.problem_id.str.startswith("single")].value_counts()
    print(f"{len(vc)} проблем, {out.problem_id.str.startswith('single').sum()} одиночных")
    print(vc.to_string())
