# Banks, distribution and custom training

[По-русски](#банки-и-обучение-на-заказ)

## Use or publish a bank

DPA is available under MPL-2.0. You can build commercial products with it. A bank is a separate artifact bound to a particular checkpoint. The DPA software license does not decide the rights to a model, corpus or independently created bank.

The free [RU Smoke example](RU_SMOKE.md) is a reproducible integration test. There is no general-purpose Russian bank for 35B in this release.

Include the following in a bank listing.

- The bank version, author, usage terms and redistribution policy.
- Checkpoint, tokenizer and PLE identifiers, bank file SHA-256 and byte count.
- Supported host profiles, activation examples and known misses.
- Data provenance, consent and any data or model restrictions.
- Comparisons against base on held-out inputs, including no-hit and retention tests.
- Installation, compatibility check, update and rollback instructions.

Use trusted banks and verify a checksum obtained through a trusted channel. Never force compatibility by changing a header. To return to base, send `"dpa_banks": []`. Retain the previous file if you may need to roll back.

## Custom work

Potential projects include terminology, domain-specific phrasing and house style. To discuss feasibility, open a **Bank request** issue with the public model identifier, desired behavior, intended setting and a synthetic example. Leave out proprietary data, customer names, credentials and private prompts.

Before any work starts, agree on data rights, handling and deletion, evaluation criteria, deliverables, price and redistribution rights. An issue is a public inquiry only. No order, pricing, turnaround or performance guarantee is implied. Bank artifacts and paid work stay out of the runtime source tree.

## Банки и обучение на заказ

MPL-2.0 допускает коммерческое использование DPA. Для конкретного банка отдельно проверяются права на модель, данные и распространение результата. В выпуске есть бесплатная демонстрация RU Smoke. Она подходит для проверки механизма на маленькой тестовой модели.

Для обсуждения задачи создайте обращение **Bank request**. Укажите публичное имя модели, область применения, желаемое поведение и вымышленный пример. Не публикуйте договоры, клиентские данные, реальные переписки или закрытые материалы.

До начала работ отдельно согласуются критерии качества на отложенных примерах, порядок обработки и удаления данных, стоимость, условия передачи и распространения банка. Публичное обращение не оформляет заказ.
