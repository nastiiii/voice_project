# Medical Voice Assistant Prototype

Скрипт автоматизирует базовый пайплайн для ассистента врача:

1. извлекает аудио из видео приема
2. распознает речь через ASR
3. передает транскрипт в LLM через OpenRouter
4. сохраняет медицинскую выжимку в строгом JSON

## Артефакты

- `data/patient_video.mp4` - исходное видео из папки проекта
- `data/patient_audio.wav` - извлеченное аудио в WAV 16 kHz mono
- `data/transcript.txt` - промежуточный результат ASR
- `result.json` - итоговая структурированная выжимка
- `src/medical_note.py` - CLI-скрипт пайплайна

## Выбор инструментов

Для ASR выбран `faster-whisper`: это локальная реализация Whisper на CTranslate2, которая быстрее классического `openai-whisper` на CPU и не требует отправки медицинского аудио во внешний сервис.

Для LLM-структурирования выбран OpenRouter. Он дает один API-ключ для разных моделей и использует OpenAI-compatible формат `/chat/completions`, поэтому интеграция остается простой. По умолчанию используется модель `anthropic/claude-3.5-haiku`, но ее можно заменить параметром `--llm-model`.

API-ключ обязателен и читается только из переменной окружения `OPENROUTER_API_KEY`. Ключ не хранится в репозитории

## Локальный запуск

Требования:

- Python 3.11+
- `ffmpeg`

Установка:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

Ключ OpenRouter можно создать здесь: https://openrouter.ai/settings/keys.

Запуск по готовому транскрипту:

```bash
export OPENROUTER_API_KEY="..."
.venv/bin/python src/medical_note.py --skip-asr
```

Полный запуск по всему видео:

```bash
export OPENROUTER_API_KEY="..."
.venv/bin/python src/medical_note.py
```

Запуск только на первых 3 минутах видео:

```bash
export OPENROUTER_API_KEY="..."
.venv/bin/python src/medical_note.py --seconds 180
```

Выбор другой модели OpenRouter:

```bash
.venv/bin/python src/medical_note.py --skip-asr --llm-model openai/gpt-4o-mini
```

Результат будет сохранен в `result.json`.

## Формат результата

```json
{
  "patient_complaints": ["..."],
  "anamnesis": "...",
  "doctor_recommendations": ["..."],
  "is_urgent": true
}
```

Если в диалоге не прозвучали назначения, лекарства или дозировки, поле `doctor_recommendations` остаётся пустым массивом

## Полное Видео

Скрипт может обработать полное видео. Сейчас параметр `--seconds` необязательный:

- без `--seconds` обрабатывается весь файл
- с `--seconds 180` обрабатываются только первые 3 минуты

Для длинных записей важно, чтобы выбранная LLM-модель поддерживала достаточный контекст
