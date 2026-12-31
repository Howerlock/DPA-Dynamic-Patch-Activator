# RU Smoke · three Russian completions

[English instructions](#english) · [Русская инструкция](#русский)

| Prompt | Base | `ru-smoke` | Base again |
|---|---|---|---|
| Дождь стучит по | word69 | крыше | word69 |
| Снег лежит на | word240 | ветках | word240 |
| Кот уснул у | word22 | окна | word22 |

## English

The first two commands below prepare a **synthetic** Qwen4Exp checkpoint on CPU and train a matching bank. Run them from the unpacked trainer. Use a new output directory. The fixture has random weights and a 256-token vocabulary. It cannot teach a production model Russian. No external model download is needed.

## Русский

Распакуйте отдельный архив тренера. Из его каталога выполните две команды ниже. Потребуется новое имя выходной папки. Первая команда ставит зависимости CPU, вторая создаёт крошечную модель со случайными весами и словарём на 256 токенов и обучает банк. Модель не скачивается. Этот банк работает только с созданной тестовой моделью.

```bash
./dpa-trainer setup
./dpa-trainer demo "$HOME/dpa-ru-demo"
```

**Optional prebuilt bank / Готовый пример.** With the separate RU Smoke bundle in the same parent directory as the extracted trainer, use the following command *instead of* the second command above. Она проверит готовый банк без обучения.

```bash
./dpa-trainer demo "$HOME/dpa-ru-demo" --bank ../dpa-ru-smoke/ru-smoke.dpa
```

The demo checks all three activations against the base and saves the model, bank and `results.json`. Checkpoint hashes must match. If the local model differs, generate a fresh bank locally. При несовпадении идентификаторов повторите вариант с локальным обучением в новой папке.

## Optional HTTP test / Проверка HTTP

Use an installed Transformers 5.26.0 server in its own shell. From the **host kit** directory, run the following. Потребуется отдельное окружение с рабочей командой `transformers serve`. Запускайте из каталога основного комплекта.

```bash
source ./activate transformers --banks "$HOME/dpa-ru-demo/banks" --trace
transformers serve "$HOME/dpa-ru-demo/model" --host 127.0.0.1 --port 8765 --device cpu --attn-implementation eager --dtype float32
```

In a second terminal run the following from the repository root. Во втором терминале из корня репозитория выполните проверку.

```bash
python3 -I -B examples/check_ru.py
```

The same file ships as `check_ru.py` inside the RU Smoke bundle. The client sends nine requests to localhost, compares both selection domains and checks the exact return to base. Stop the server with Ctrl+C and run `dpa-off` in its shell.

В архиве RU Smoke тот же клиент лежит в `check_ru.py`. Девять локальных запросов проверяют два варианта выбора и точный возврат к базе. Сервер можно остановить через Ctrl+C, затем выполнить `dpa-off`.

## Bank card

- Three original positive examples, trained and tested on the same inputs. No holdout, score or language improvement claim.
- 8 epochs, learning rate 0.1, 24 updates, 48 addressed rows × 128 values, DPANB001. Each positive request hit 16 heads.
- Reference build on CPU with PyTorch 2.11.0 and Transformers 5.26.0. The model is generated from seed 91. No third-party weights or user prompts are included.
- Example bank SHA-256 `6d8ca3f1a179c2a7143dd919a4b55adebb76898f4978f2b2996405bab7cb4291`.
- The example is part of the DPA demonstration. Terms for unrelated banks are independent.
