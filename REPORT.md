# Помнить решение, а не описание? Контролируемый тест Decision-Impact Retrieval

## Краткий вывод

Да, память, ориентированная на будущие решения, полезнее семантической памяти — но только когда семантическая похожесть перестаёт быть надёжным proxy полезности. В полностью aligned-среде proposed method DIR и Semantic RAG статистически неразличимы: 93.4% против 92.3%, paired difference +1.1 п.п., 95% CI [−0.4; +2.5]. При полном mismatch DIR достигает 94.4%, а Semantic RAG — 28.0%: разница +66.4 п.п. [64.5; 68.3]. Interaction между крайними режимами равен +65.3 п.п. [63.0; 67.9].

Преимущество объясняется именно изменением качества retrieval, а не ростом доступной памяти. При увеличении mismatch корреляция cosine similarity с фактической полезностью воспоминания падает с ρ=0.377 до 0.033; у DIR utility score она остаётся почти постоянной, 0.387→0.372. При том же бюджете `B=32` и `k=5` rule precision Semantic RAG падает с 0.724 до 0.139, а у DIR остаётся 0.725→0.687.

Дополнительная гипотеза дала ограничивающий результат. После резкой смены всех конвенций обычный DIR в первые `B` шагов падает до 49.5%. Временное затухание, настроенное только на development seed’ах, повышает результат до 60.7%: +11.2 п.п. [7.0; 15.4]. Но при смене лишь 25% правил оно вредит (−15.6 п.п.), а после заполнения банка новыми наблюдениями обычный DIR снова лучше. Значит, «полезность для решения» не является вечным свойством опыта: она условна относительно текущего режима, и recency следует включать по сигналу drift, а не всегда.

![Accuracy as semantic–decision mismatch increases](artifacts/main/mismatch_accuracy.png)

## 1. Исследовательский вопрос и гипотезы

Исходная идея [Zou et al., 2026](https://arxiv.org/abs/2605.10870) формулирует ограниченную память как decision rate–distortion problem: два опыта можно безопасно объединять, если они допускают общее почти оптимальное действие. Здесь проверяется более узкое прикладное следствие этой идеи для retrieval-памяти трансформерного агента.

**H1, основная.** Выигрыш decision-centric retrieval относительно semantic retrieval должен расти вместе с рассогласованием между описательной похожестью и полезностью для действия. В aligned-режиме преимущества быть не должно.

**H2, собственная.** Decision-equivalence устаревает при нестационарности. После резкого изменения правил time-aware DIR должен быстрее адаптироваться, но постоянный recency penalty может ухудшить стационарную работу и слабый drift.

До анализа test-результатов были зафиксированы главные контрасты: `DIR − Semantic` при α=0 и α=1, их difference-in-differences, а также `Time-aware DIR − DIR` в раннем окне после полного drift. Интервалы строятся paired bootstrap по независимым seed’ам, а не по отдельным временным шагам.

## 2. Последовательная текстовая среда

Каждая сессия моделирует нового пользователя или workspace. На шаге агент получает естественно-языковой запрос, выбирает один из четырёх инструментов и получает feedback с правильным действием. Текст объединяет два фактора:

- **тема** — security, travel, medicine, finance, software, research, support или media; она доминирует в описании и определяет семантическую похожесть;
- **проектная конвенция** — один из восьми коротких routing-маркеров; в данной сессии она стабильно отображается в действие, но это отображение случайно и сбалансированно переставляется между сессиями.

Текущий текст сам по себе недостаточен: даже зная маркер, нельзя знать его действие в новой сессии без feedback из прошлого опыта. Полезен опыт с той же конвенцией или с совместимым feedback-действием.

Параметр α управляет только связью темы и конвенции:

\[
P(\text{topic}=\text{rule}\bmod 8)=1-\alpha+\alpha/8.
\]

При α=0 тема однозначно указывает на правило; семантически похожий опыт полезен. При α=1 тема и правило независимы; одинаковые темы могут требовать разных действий, а одно правило встречается в разных темах. Эмпирический alignment в retained run меняется от 1.000 до 0.123, как и предсказывает генератор.

В drift-режиме в середине последовательности меняется действие для 25%, 50% или 100% конвенций. Это делает ранее полезный опыт контрфактически вредным, не меняя его текст.

## 3. Агент и память

### 3.1 Общий бюджет

Все методы используют один и тот же FIFO-банк из последних `B` полных взаимодействий; retained main setting — `B=32`. В runtime context попадают ровно `k=5` записей. Единица опыта содержит текст ситуации и полученное feedback-действие. Различается только правило выбора этих пяти записей, поэтому число доступных эпизодов, токенов и downstream vote одинаково.

Действие определяется взвешенным голосованием feedback-действий в извлечённых записях. Это намеренно простой и фиксированный reader: эксперимент изолирует качество памяти, а не способность большого генератора скрыто исправить плохой retrieval.

### 3.2 Proposed method: Decision-Impact Retrieval (DIR)

DIR — cross-encoder на базе двухслойного BERT (`google/bert_uncased_L-2_H-128_A-2`, 4.39M параметров). Он получает пару «текущий запрос, прошлый запрос» и предсказывает вероятность того, что применение feedback-действия прошлого опыта будет правильным для текущего запроса.

Training label — не совпадение текста и не latent rule, а фактическая decision utility: `1`, если действия пары совпадают в независимо сгенерированной сессии. Rule→action mapping случайно создаётся заново для каждой пары, поэтому модель не может выучить глобальную таблицу действий. Она обучается на 12,000 парах, проверяется на 2,000 disjoint парах и затем замораживается; validation accuracy — 89.0%.

Важно: совпадение темы в training pairs рандомизировано независимо от совпадения decision rule. Отдельный regression-test проверяет, что positive rate не отличается между same-topic и different-topic парами. Этот контроль был добавлен после того, как pilot sanity-check обнаружил возможный антисемантический shortcut; все финальные числа получены после полного переобучения и повторного frozen test.

### 3.3 Baselines и контроли

- **Semantic RAG:** mean-pooled embeddings того же pretrained BERT, cosine top-k. Модель не видит utility labels.
- **Recency:** последние `k` эпизодов.
- **Random:** `k` случайных записей из того же банка.
- **Time-aware DIR:** `logit(p_utility) − age/τ`; `τ=4` выбран на четырёх development seed’ах, test закрыт.
- **No memory:** фиксированное действие; диагностический нижний предел около 25%.
- **Oracle:** знает, какое прошлое feedback-действие совместимо с текущим; только верхний предел.

## 4. Протокол и метрики

В каждой из 12 test-сессий 220 шагов; первые 24 используются как burn-in, оставшиеся 196 оцениваются. Основной mismatch sweep содержит 5 значений α. Budget frontier использует `B∈{8,16,32,64}` при α∈{0,1}. Drift sweep меняет 0%, 25%, 50% или 100% правил в середине сессии.

Основная метрика — decision accuracy; regret равен `1−accuracy`. Механизм проверяют retrieval rule precision, action precision и Spearman correlation между retrieval score и истинной полезностью кандидата. Для drift отдельно оцениваются первые `B` шагов после изменения и поздняя фаза.

Полный retained artifact содержит 204 seed-condition конфигурации × 7 методов × 196 шагов = 279,888 уникальных решений. Integrity audit проверяет кардинальность, отсутствие дубликатов, временные границы, одинаковый состав методов, соблюдение бюджета и раздельность development/test seed’ов.

## 5. Результаты

### 5.1 Центральная гипотеза

| Mismatch α | Semantic RAG | DIR | Paired Δ DIR−Semantic (95% CI) |
|---:|---:|---:|---:|
| 0.00 | 92.3% | 93.4% | +1.1 [−0.4; +2.5] п.п. |
| 0.25 | 71.4% | 93.9% | +22.5 [20.0; 25.2] п.п. |
| 0.50 | 49.8% | 93.8% | +44.0 [41.2; 46.5] п.п. |
| 0.75 | 32.5% | 92.4% | +59.9 [57.7; 62.2] п.п. |
| 1.00 | 28.0% | 94.4% | +66.4 [64.5; 68.3] п.п. |

В aligned-режиме различия нет: оба метода извлекают одну и ту же decision class через тему. При росте α Semantic RAG монотонно теряет полезный опыт, а DIR остаётся на 92–94%. Difference-in-differences между α=0 и α=1 составляет +65.3 п.п. [63.0; 67.9], что подтверждает H1.

### 5.2 Проверка механизма

![Correlation between retrieval score and decision utility](artifacts/main/retrieval_diagnostics.png)

Semantic score перестаёт предсказывать utility ровно тогда, когда рушится accuracy: Spearman ρ падает 0.377→0.033, retrieval action precision — 0.775→0.268. У DIR ρ остаётся 0.387→0.372, action precision — 0.765→0.732. Это снижает вероятность альтернативного объяснения «DIR просто лучше классифицирует ответы»: измеренное промежуточное звено — выбор полезного прошлого опыта — изменяется ожидаемым образом.

### 5.3 Бюджет памяти

![Memory–accuracy frontier](artifacts/main/budget_frontier.png)

При α=0 больший банк помогает обоим методам, и при `B=64` они практически совпадают с oracle: 99.1% DIR и 98.9% Semantic. При α=1 увеличение банка не спасает неправильную метрику: Semantic остаётся 28.3–30.2%, тогда как DIR растёт с 64.2% (`B=8`) до 96.0% (`B=64`). Значит, «больше памяти» не компенсирует retrieval, систематически организованный по нерелевантной геометрии.

### 5.4 Собственная гипотеза: drift

![Early post-drift accuracy](artifacts/main/drift_boundary.png)

| Изменено правил | DIR, первые B шагов | Time-aware DIR | Paired Δ time-aware−DIR |
|---:|---:|---:|---:|
| 25% | 85.9% | 70.3% | −15.6 [−20.6; −10.7] п.п. |
| 50% | 70.1% | 72.9% | +2.9 [−1.3; +7.8] п.п. |
| 100% | 49.5% | 60.7% | +11.2 [7.0; 15.4] п.п. |

H2 подтверждается лишь условно. При полном drift decay ускоряет забывание конфликтующего опыта. При слабом drift он выбрасывает много всё ещё полезных старых решений и существенно ухудшает результат. В поздней фазе обычный DIR восстанавливается до 94.4%, а time-aware остаётся на 71.9%. Следовательно, следующий метод должен сначала сертифицировать drift по новым residual-конфликтам и только затем временно усиливать forgetting.

## 6. Альтернативные объяснения и границы claim

1. **Supervision, а не магия метрики.** DIR обучен на utility labels, Semantic RAG — нет. Это намеренная разница между decision-aware и descriptive objectives, но эксперимент не утверждает, что cross-encoder архитектурно лучше. Нужен matched fine-tuned semantic control, обученный на topic/paraphrase labels с тем же числом пар.
2. **Синтетический стабильный маркер.** Среда проверяет идентифицируемый causal mechanism, но не доказывает перенос на открытые пользовательские диалоги, где decision identity латентна, многомерна и может быть выражена неявно.
3. **Полный feedback.** Агент получает правильное действие после шага. При bandit feedback с наблюдением только reward обучение compatibility будет медленнее и потребует exploration/confidence bounds.
4. **Исследован retrieval, не весь lifecycle.** Persistent банк у всех FIFO; DIR управляет runtime retrieval, но не retention/compression. Вывод нельзя автоматически переносить на learned summaries, adapters или параметрическую память.
5. **Один компактный backbone.** Одинаковый BERT-класс контролирует размер модели, но не проверяет другие tokenizers, sentence encoders или большие генераторы.
6. **Twelve-seed uncertainty.** Paired intervals устойчивы для крупного mismatch-эффекта, но тонкие различия около α=0 и drift=0.5 требуют большего числа независимых сессий.
7. **Oracle не реалистичный baseline.** Он служит только диагностическим потолком и не поддерживает claims о практической достижимости 100%.

Самый сильный поддержанный вывод таков: при фиксированном банке и runtime budget обученный decision-utility score сохраняет полезность retrieval при контролируемом разрушении связи между семантикой и действием. Эксперимент не доказывает универсальное превосходство decision-centric памяти и прямо показывает два режима, где преимущество исчезает или меняет знак: aligned descriptions и слабый/завершившийся drift при агрессивном forgetting.

## 7. Следующий эксперимент

Следующий шаг — **Residual-Certified Adaptive DIR**. Система должна хранить для каждого decision cluster распределение feedback, а не только точечное действие. Временное затухание включается, лишь когда новый опыт создаёт статистически подтверждённый cannot-link conflict с прежним кластером. Кандидат на split/forgetting принимается на disjoint promotion stream только если снижает held-out decision regret после penalty за дополнительные состояния.

Минимальный factorial design:

- stationary / abrupt drift / gradual drift;
- clean full feedback / 10–30% label noise / bandit reward;
- fixed DIR / always-decay DIR / residual-certified adaptive DIR;
- matched semantic cross-encoder и reward-profile clustering как усиленные baselines;
- frozen transfer на новых paraphrase families и новых темах.

Этот эксперимент проверит не только «что помнить», но и более трудный lifelong-вопрос: **когда накопленное решение перестаёт быть тем решением, которое стоит помнить**.

## 8. Claim-to-evidence map

| Claim | Evidence | Допустимый вывод |
|---|---|---|
| Advantage grows with mismatch | `hypothesis_tests.json`, mismatch figure | causal effect within the controlled generator |
| Retrieval mechanism changes as intended | `diagnostics.csv`, diagnostics figure | DIR score remains correlated with observed utility |
| More memory does not repair a mismatched metric | budget figure and seed summaries | true for `B=8…64` in this environment |
| Time decay helps severe early drift | phase summaries and paired CI | true for abrupt 100% remapping and selected τ |
| Time decay is not universally beneficial | mild and late drift rows | adaptive gating is motivated, not yet tested |
| Run is complete and frozen | `integrity_audit.json`, `run_manifest.json` | artifact cardinality and protocol partitions pass |

## References

- Zou, M. et al. (2026). [Remember the Decision, Not the Description: A Rate-Distortion Framework for Agent Memory](https://arxiv.org/abs/2605.10870).
- Devlin, J. et al. (2019). [BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding](https://aclanthology.org/N19-1423/).
