# Streaming subscriptions

[Data / Данные](https://www.kaggle.com/competitions/predicting-subscription-to-a-streaming-service/data)

Can viewing features beat the majority class?

Можно ли превзойти прогноз самого частого класса?

All results are local. Nothing was submitted to a competition.

Все результаты получены локально. Заявки на соревнования не отправлялись.

[Notebook / Ноутбук](study.ipynb) · [Results / Результаты](trials.json)

## Holdout / Проверка · Accuracy 0.899792

The constant no prediction tied for first. It missed all 962 subscribers on holdout. Accuracy masks zero recall here. The export follows template IDs in test row order, assuming positional alignment with user_id.

Постоянный ответ no разделил первое место. Все 962 подписки на контрольной выборке пропущены. При высокой доле правильных ответов полнота равна нулю. ID взяты из шаблона в предположении, что порядок строк совпадает с порядком user_id в тесте.

| Validation / Валидация | Accuracy |
| --- | ---: |
| baseline | 0.899870 |
| linear | 0.899870 |
| balanced | 0.496354 |
| only_age | 0.899870 |
| tree4 | 0.899870 |
| tree8 | 0.899870 |
| tree14 | 0.899870 |
| extra | 0.899870 |
| small | 0.899870 |
| medium | 0.899870 |
| wide | 0.899870 |
| slow | 0.899870 |
| pair | 0.899870 |
| three | 0.899870 |
| tuned | 0.899870 |

## Reproduce / Повторить

Put the source files in `data/` and run from the repository root with Python 3.12. Outputs stay in `output/`.

Поместите исходные файлы в `data/` и выполните команды из корня проекта с Python 3.12. Результаты сохраняются в `output/`.

```bash
python -m pip install -r requirements.txt
python check_inputs.py
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python train.py
python check_output.py
python -m unittest
diff trials.json output/trials.json
```

Git author and committer dates were reconstructed retrospectively to reflect a 2024 study schedule.
