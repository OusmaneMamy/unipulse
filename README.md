# UniPulse : prototype pour le hackathon NeuroVision Lab (cas 02)

Un outil d'IA qui lit les messages des étudiants et du personnel et en sort une liste de **problèmes communs**. Pour chaque problème, il donne le nombre de messages, le lieu, la période, la raison du regroupement, le service à qui le transmettre, une recommandation et une priorité.

## Lancer en 3 commandes

```bash
pip install -r requirements.txt
python data/generate_data.py          # régénère les données de démo (déjà fournies)
streamlit run app.py                  # ouvre http://localhost:8501
```

Pour activer le mode « vrais embeddings » (fortement recommandé si vous avez Internet) :
```bash
pip install sentence-transformers     # la 1re analyse télécharge le modèle (~470 Mo)
```
Ensuite, relancez `python evaluate.py` sur les 3 jeux de test et ajustez si besoin les deux seuils dans `unipulse/engine.py` (`min_sim`, `other_sim`). Je n'ai pas pu tester ce mode ici : le modèle n'était pas téléchargeable depuis mon environnement.

## Structure

| Fichier | Rôle |
|---|---|
| `unipulse/engine.py` | Tout le moteur IA (le cœur à présenter au jury) |
| `app.py` | Interface Streamlit : tableau, fiches problèmes, graphiques, export CSV et Excel |
| `evaluate.py` | Mesure la qualité sur des données étiquetées (critère « Правильность ») |
| `data/generate_data.py` | Génère `appeals.csv` (339 messages), `departments.csv` et `ground_truth.csv` |
| `data/hard_test/` | 43 messages aux formulations inhabituelles (utilisés pour améliorer les règles) |
| `data/blind_test/` | 24 messages écrits **après** les réglages : c'est le score honnête |

## Comment fonctionne le moteur (à expliquer au jury)

1. **Chargement** : accepte des noms de colonnes en anglais ou en russe, des séparateurs `,` ou `;`, et des dates ISO ou `jj.mm.aaaa`. Les colonnes absentes sont tolérées.
2. **Extraction des détails** par expressions régulières : salle (`ауд. 305`, `в 305-й`, `512: ...`), bâtiment, étage, foyer. Si une salle apparaît ailleurs avec son bâtiment, le bâtiment est déduit.
3. **Thème**, en hybride :
   - des règles par mots-clés **sur les lemmes** (pymorphy3 : « мёрзнем » devient « мёрзнуть »), précises et explicables ;
   - un **modèle ML de voisins sémantiques** (kNN) pour les messages sans mot-clé : il les rattache au thème des messages les plus proches en sens, et la fiche affiche « ressemble au #… » ;
   - ce qui reste inconnu est regroupé par similarité, ce qui fait apparaître de **nouveaux thèmes** (ex. parking).
4. **Regroupement** = famille de thème + lieu + fenêtre de temps. Ainsi la panne réseau du lundi en 305 et celle du jeudi en 305 sont deux problèmes distincts, de même que le projecteur de la 210 et celui de la 315. Un message UComplex envoyé depuis la 305 au même moment est fusionné avec la panne réseau, comme sur la slide 5.
5. **Routage** vers le service via `departments.csv`, par proximité de sens. Ça marche même si le jury renomme les services, par exemple « АХЧ » au lieu de « Служба эксплуатации » (testé).
6. **Fiche problème** : uniquement des faits observés. Le titre dit « Возможная проблема », la cause n'est jamais inventée et la mention « Решение подтверждает сотрудник » est affichée, avec une case à cocher qui part dans l'export.

## Résultats mesurés (mode sans réseau de neurones : TF-IDF + lemmes)

| Jeu de test | Problèmes retrouvés | Mélange de problèmes différents | Bon service |
|---|---|---|---|
| Démo (339 messages) | 16/16 | aucun (homogeneity 0,999) | 100 % |
| Formulations difficiles (43) | 9/10 | aucun (0,987) | 97 % |
| **Test à l'aveugle (24)** | **6/8** | **aucun (1,000)** | **78 %** (les inconnus vont en « routage manuel ») |

Lancer : `python evaluate.py --appeals data/blind_test/appeals.csv --truth data/blind_test/ground_truth.csv`

**Limites connues, à dire honnêtement au jury :**
- Sans réseau de neurones, une formulation totalement nouvelle (« светильники не горят », « стипендия ») n'est pas reconnue et devient un problème isolé. Le système préfère **séparer plutôt que mélanger**, conformément au cahier des charges.
- Sans date, le système ne peut pas distinguer deux incidents dans la même salle à des jours différents.
- « Экономия времени » est estimée à 30 s de lecture manuelle par message. Chronométrez-vous sur 50 messages pour avoir un vrai chiffre à présenter (critère « Польза »).

## Idées pour la 2e journée (bonus)
- Activer `sentence-transformers` et comparer les scores avant/après : c'est un argument fort pour le critère « Качество ИИ ».
- Utiliser un LLM (GigaChat ou YandexGPT) **uniquement** pour reformuler le titre de la fiche, jamais pour inventer une cause.
- Une alerte « problème au niveau du bâtiment » quand plusieurs salles d'un même bâtiment signalent la même panne en même temps.

## Pitch de 30 secondes pour le jury (en russe)
> UniPulse за секунды превращает сотни обращений в короткий список проблем: что сломалось, где, сколько людей пострадало и кому передать. ИИ понимает смысл, а не только совпадение слов: «нет сети», «пропал интернет» и «не открывается UComplex» в одной аудитории — это одна проблема. При этом разные аудитории и разные дни система не смешивает. Каждая карточка объясняет, почему сообщения связаны, а финальное решение принимает сотрудник. На слепом тесте система ни разу не объединила разные проблемы.

## Живая демонстрация по QR-коду

Жюри сканирует QR-код на экране, пишет обращение с телефона и через 2–3 секунды видит его на экране в нужной карточке (или новую карточку, если такой проблемы ещё не было).

1. `pip install -r requirements.txt` (добавлен `qrcode[pil]`).
2. `streamlit run app.py`, загрузить данные, нажать «Анализировать».
3. Открыть туннель, чтобы телефоны видели ноутбук: `cloudflared tunnel --url http://localhost:8501` (или `ngrok http 8501`).
4. В боковой панели, раздел «3. Живая демонстрация»: вставить адрес туннеля и включить «Принимать обращения по QR-коду».
5. Телефон открывает `<адрес>/?mode=form`: форма без имени и контактов, до 5 обращений, фильтр мата, кнопка «Скрыть» на экране.

Файлы: `unipulse/live.py` (общее хранилище, модерация, QR), `app.py` (форма и панель). Живые обращения сохраняются в базе `data/unipulse.db`; кнопка «Очистить живые обращения» сбрасывает их.
«Время демо = продолжение набора»: новое сообщение получает время сразу после последнего сообщения набора, иначе оно открыло бы «новый инцидент» через несколько дней.

## Новые функции (день 2)

| Функция | Где | Как работает |
|---|---|---|
| **«+1» вместо дубля** | форма на телефоне | Перед сохранением ИИ ищет похожую проблему. Если нашёл — «+1, у меня то же самое» (голос, без нового текста) или «Нет, это другое». |
| **Влияние (≈)** | таблица и карточки | Аудитория: пары за период × студентов в группе. Остальное: (обращения + «+1») × «молчаливых на одного написавшего». Допущения — ползунки в разделе «4»; везде «≈». |
| **Повторный инцидент** | карточки | Та же тема в той же аудитории, новый всплеск через ≥ 24 ч (в наборе: сеть в 3-21, 02.12 и 08.12). |
| **Статусы и эскалация** | карточки | «Новая / Передано / Решено / Отменено». Обращения через N ч после «Передано» → эскалация; после «Решено» → «проблема вернулась». Время — шкала данных (демо-время). |
| **Утренняя сводка** | верх экрана | Последние 24 ч против предыдущих: новые (≥ 2 обращений), одиночные сигналы, растущие, «затихли» (≠ решены). Кнопка копирования. |
| **Профиль по часам** | вкладка «Динамика» | Когда приходят жалобы. С несколькими неделями данных станет прогнозом пика (сейчас данных на прогноз мало — это честно говорим жюри). |

Логика — в `unipulse/features.py`. Адрес в поле «Публичный адрес» теперь дополняется сам: `192.168.1.202` → `http://192.168.1.202:8501`.


## ИИ берёт на себя больше работы (день 2)

**Что изменилось в движке (`unipulse/engine.py`)**
- **Контекст «то же место и время» + смысл.** Сообщение без ключевых слов из той же аудитории в то же время, что и известный инцидент, ИИ относит к нему; если кандидатов несколько (в 3-21 одновременно холодно и нет сети) — выбирает по смысловой близости.
- **Название новой темы = самое типичное обращение группы (медоид)** вместо «Прочее: слово, слово, слово».
- **Выбор отдела по смыслу:** словарь учится только на описаниях отделов из `departments.csv`, поэтому решение стабильно и работает с любыми названиями отделов.
- **Темы из зон ответственности официального кейса:** стипендия, матпомощь, ЭБС, конференции, семинары, конкурсы, перевод, академотпуск, оплата картой. Аудитории вида «3-21» теперь распознаются в тексте. Системная проблема без новых обращений 36 ч = новая «волна».
- **Режим «Только ИИ по смыслу» (эксперимент):** ИИ группирует всё сам, правила только запрещают смешивать разные темы, аудитории и инциденты.

**Размеченный официальный набор:** `data/official/ground_truth.csv` (40 проблем, 42 одиночных), правила разметки открыты в `data/official/make_truth.py`. Разметку делали люди по смыслу обращений; движок её не видит.

**Результаты (без нейросети, `python compare.py`)**

| Набор | Было | Стало |
|---|---|---|
| Официальный кейс (500) | 11/40 проблем, ARI 0,49, отдел 51 % | **28/40, ARI 0,84, отдел 80 %** |
| Демо (339) | 16/16, отдел 100 % | 16/16, отдел 99 % |
| Сложные формулировки (43) | 9/10, отдел 97 % | 9/10, отдел 97 % |
| Слепой тест (24) | 6/8, отдел 78 % | **7/8, отдел 96 %** |

Смешивания разных проблем почти нет (homogeneity 0,98–1,00).

**Честно о режиме «Только ИИ»:** без нейросети он хуже гибрида (на официальном наборе 2–4/40): TF-IDF видит только общие буквы и не понимает, что «сайты не открываются» и «нет сети» — одно и то же. Нейросеть это понимает, но в среде разработки её нельзя было скачать. На своём ноутбуке:
```bash
pip install sentence-transformers
python compare.py 0.45 0.55 0.65     # гибрид с нейросетью + «только ИИ» с тремя порогами
```
Если «только ИИ» с нейросетью обгонит гибрид — поставьте лучший порог в `SEM_THRESHOLD["neural"]` и покажите жюри таблицу «до / после».

Что ещё не решено без нейросети: перефразы без общих слов (например, «светильники мигают» и «не горят лампы» в 210), предложения (зарядки, места для учёбы, календарь) распадаются на 2–4 группы и идут на ручную маршрутизацию.


## Поручения: кто решает проблему и в каком она состоянии

- **Вкладка «Поручения»** — таблица-пульт: ответственный (ФИО), статус, срок и комментарий редактируются прямо в таблице; фильтр по сотруднику («мои задачи»). Сверху счётчики: без ответственного, в работе, ожидают, требуют внимания.
- **В карточке проблемы** — форма «Поручение» с теми же полями и журналом изменений («09.12 14:39 — ответственный: …; статус: Назначена»).
- **Статусы:** Новая → Назначена → В работе → Ожидает (нужна информация, запчасть, другой отдел) → Решена / Отклонена. Назначили ответственного — статус сам становится «Назначена».
- **Контроль:** «[просрочено]», если срок прошёл, а задача открыта; «[эскалация]», если обращения продолжают приходить через 24 ч после взятия в работу; «[вернулась]», если после «Решена» пришли новые обращения. Это видно в таблицах, карточке и утренней сводке.
- Всё попадает в отчёт CSV / Excel (ответственный, срок, комментарий, журнал).


## База данных (SQLite)

Всё, что нельзя терять, хранится в одном файле `data/unipulse.db` (SQLite встроен в Python — ничего устанавливать не нужно). Код — `unipulse/db.py`.

| Таблица | Что хранит |
|---|---|
| `datasets` | последний загруженный набор (CSV обращений и подразделений) — после перезапуска не нужно загружать файлы заново |
| `appeals` | все обращения: из файла (`source='file'`) и с телефонов (`source='live'`, со скрытием модератором) |
| `tasks` | поручение по проблеме: статус, ответственный, срок, комментарий, когда сменился статус |
| `task_history` | журнал всех изменений поручений |
| `votes` | голоса «+1» с датой |
| `staff` | справочник сотрудников (редактируется во вкладке «Поручения»; стартовый список — должности-заглушки) |

- Порядок выбора данных: загруженный файл → последний набор из базы → демо-набор.
- Кнопка «Скачать базу данных (.db)» внизу страницы — копия всей базы одним файлом (открывается в DB Browser for SQLite).
- Начать с чистого листа: остановить приложение и удалить `data/unipulse.db`.
- В продакшене тот же код переносится на PostgreSQL заменой подключения в `db.py`.
