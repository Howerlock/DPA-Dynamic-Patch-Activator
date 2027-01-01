![DPA · Dynamic Patch Activator · SEKAI / EVA Engineering](docs/dpa.svg)

# Один сервер Qwen4. Свой банк на запрос

**0.5.0 Developer Alpha** · Linux x86-64 · Только текст · [MPL-2.0](LICENSE)

**Dynamic Patch Activator (DPA)** — расширение для движков инференса Qwen4. Клиент выбирает через API один или несколько **банков** — файлов с обученными векторами. Пересборка движка не требуется. После запуска с DPA банки можно менять без перезагрузки модели.

[**Попробовать альфу**](#попробовать-альфу) · [Тесты на 35B](#результаты-на-qwen4-35b) · [Движки](#проверенные-движки) · [Тренер](trainer/README.md) · [English](README.md)

<a name="как-подключить-банк-к-запросу"></a><a name="что-меняется-в-запросе"></a>

## Банки агента и проекта

Приложение передаёт имена совместимых банков в `POST /v1/chat/completions`. Например, у двух агентов общий банк терминов проекта и разные банки стиля.

| Запрос | Поле `dpa_banks` |
|---|---|
| Редактор · проект Atlas | `["ru", "editor", "atlas"]` |
| Рецензент · проект Atlas | `["ru", "reviewer", "atlas"]` |
| Редактор · проект Orion | `["ru", "editor", "orion"]` |
| Базовая модель | `[]` |

Если заменить файл банка, начатые запросы сохранят свою версию. Слотами, видеокартами и параметрами генерации управляет движок.

<a name="срабатывание-банка-во-время-генерации"></a><a name="когда-срабатывает-банк"></a>

> **DPA ≠ LoRA.** [LoRA](https://arxiv.org/abs/2106.09685) обучает низкоранговые поправки к матрицам весов. DPA добавляет вектор к [послойному эмбеддингу (PLE)](docs/CONTEXT.ru.md), когда текущий токен и два предыдущих совпадают с записью банка. Исходные веса и таблица PLE остаются неизменными. Файл LoRA нельзя загрузить как банк DPA.

<a name="с-чего-начать"></a>

## Попробовать альфу

**Без модели и GPU.** Скачайте [основной архив](https://github.com/Howerlock/DPA-Dynamic-Patch-Activator/releases/download/v0.5.0-alpha.1/dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz) и [SHA256SUMS](https://github.com/Howerlock/DPA-Dynamic-Patch-Activator/releases/download/v0.5.0-alpha.1/SHA256SUMS) в пустую папку. Запустите в ней Bash и выполните команды.

```bash
(
  set -e
  file=dpa-0.5.0-developer-alpha-host-api-linux-x86_64.tar.gz
  grep -F "  $file" SHA256SUMS | sha256sum -c -
  tar -xzf "$file"
  cd dpa-0.5.0-host
  ./install.sh --check
  ./dpa demo
)
```

Синтетический тест покажет **0 → 16 → 0** активных голов PLE при подключении и отключении банка.

[Системные требования](docs/RELEASE_NOTES.md#verify-and-extract) · [Обучить первый банк на CPU](docs/RU_SMOKE.md#русский)

<a name="подключение"></a><a name="что-проверено"></a>

## Проверенные движки

- **llama.cpp** b13368 и b13815 — CPU и CUDA. Модель 35B проверили на b13815 CUDA.
- **Transformers** 5.26.0, **vLLM** 0.36.0 и **SGLang** 1.0.1 — только миниатюрные тестовые модели.

DPA нужен доступ к вычислению PLE внутри движка. Банк должен соответствовать модели, токенизатору и структуре PLE. Модель 35B и обученный RU-банк из испытаний в [релиз](https://github.com/Howerlock/DPA-Dynamic-Patch-Activator/releases/tag/v0.5.0-alpha.1) не входят.

[Подключение и запросы](src/engine-adapters/external/START_RU.md) · [Совместимость и ограничения](docs/EXTERNAL_ENGINES.md#scope)

<a name="что-изменилось-на-реальной-35b"></a>

## Результаты на Qwen4 35B

**Qwen4-35B-A3B Q8_0 · 2 × RTX 2080 Ti по 22 ГиБ · llama-server b13815 CUDA**

Мы сравнили ответы с RU-банком и без него на 100 русских и 100 английских заданиях. Банк сработал в **41 случае из 200**. В **25 парах** ответы различались.

![200 пар по порядку заданий. 159 без совпадений, 16 срабатываний без изменения текста и 25 с разным текстом.](docs/hits.ru.svg)

На 80 обычных английских запросах банк не сработал ни разу. В английских пробах с числами — **19 раз из 20**. Когда модель [попросили записать *seventy* цифрами](docs/benchmark35/README.md#three-examples-from-the-public-adapter), первое совпадение возникло уже при генерации ответа.

| Выбор | Полный ответ llama-server |
|---|---|
| `[]` | The shelf holds 70 books, each one **a world waiting to be explored.** |
| `["ru"]` | The shelf holds 70 books, each one **a doorway to another world.** |

Автор заметил улучшение в разговорном русском. **Слепое сравнение не подтвердило устойчивого выигрыша.** Один ИИ оценивал пары с разными ответами. Одинаковые ответы считались ничьей.

| 200 пар на движок | Лучше RU | Ничья | Лучше база |
|---|---:|---:|---:|
| llama.cpp · публичный адаптер | 3 | 189 | 8 |
| NInfer 042 · внутренний адаптер | 7 | 191 | 2 |

**Скорость llama.cpp** при 608 входных и 64 выходных токенах — 78,62 ток/с без адаптера, 74,20 с `[]` и 68,53 с `["ru"]` (медиана).

[Полный отчёт](docs/benchmark35/README.md) · [Параллельные запросы](docs/benchmark35/README.md#switching-banks-under-load) · [Проверить результаты без модели](docs/benchmark35/README.md#inspect-or-replay)

<a name="как-участвовать-в-проекте"></a><a name="как-участвовать"></a>

---

[Сообщить о совместимости](https://github.com/Howerlock/DPA-Dynamic-Patch-Activator/issues/new?template=engine.md) · [Архитектура](docs/ARCHITECTURE.md) · [Сборка](docs/BUILD.md) · [Участие](CONTRIBUTING.md) · [Заказ банка](docs/BANKS.md) · [Безопасность](SECURITY.md)

[MPL-2.0](LICENSE) разрешает коммерческое использование. У моделей, банков, данных и [сторонних компонентов](THIRD_PARTY.md) свои условия.

**SEKAI | EVA Engineering** · Copyright (c) 2026 SEKAI | EVA Engineering contributors
