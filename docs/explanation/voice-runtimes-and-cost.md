# Voice runtimes and what they cost

Each voice assignment picks how its examiner listens, thinks and speaks. This page compares the
options on speed, accuracy and cost so the team can choose a default, and explains how each
session's cost reaches the owner's DARE wallet.

Figures come from local browser exams and benchmarks run on 2026-12-04, using recorded student
answers with added noise. Real students and microphones have not been tested yet.

## The runtimes

```mermaid
flowchart LR
    mic([Student mic]) --> choice{Assignment runtime}

    choice -->|Standard| stt[Speech-to-text<br/>Voxtral or Gemini]
    stt --> brain[Brain model<br/>Gemini Flash-Lite, falls back on stall]
    brain --> tts[Kokoro voice<br/>self-hosted]
    tts --> out([Student hears reply])
    stt -. stalls .-> whisper[Whisper backup<br/>self-hosted]
    whisper --> brain

    choice -->|Gemini Live| live[Gemini 4 Live<br/>listens, thinks and speaks]
    live --> out
```

| | Standard + Voxtral | Standard + Gemini STT | Gemini Live |
| --- | --- | --- | --- |
| What runs | Voxtral, brain model, Kokoro | Gemini transcription, brain model, Kokoro | One Google model |
| Wait for a reply | 4.0 s | 3.2 s | **0.9 s** |
| Answers transcribed word for word | 18 of 24 | **48 of 48** | All words kept in browser tests |
| Backup if recognition stalls | Whisper | Whisper | None |
| Choose brain model and voice | Yes | Yes | No (Gemini's own) |
| Status | Production | New | Google preview |

## Speed

Measured from the student's last word to the agent's voice, averaged over three answers per
runtime.

```mermaid
xychart-beta
    title "Seconds until the agent speaks (lower is better)"
    x-axis ["Gemini Live", "Standard + Gemini STT", "Standard + Voxtral"]
    y-axis "seconds" 0 --> 5
    bar [0.9, 3.2, 4.0]
```

Most of the Standard wait is the runtime confirming the student has finished (1.2 to 1.5 s of
silence, set by eagerness), then the brain model and the voice. Gemini Live detects the end of
speech itself and starts replying sooner.

## Accuracy

The same answers ran through each speech-to-text engine 24 times, half of them made quieter and
noisier.

| Engine | Word-for-word | Typical misses |
| --- | --- | --- |
| Gemini STT | 48 of 48 | None in the benchmark |
| Voxtral | 18 of 24 | "The mitochondria" heard as "Dhamita Chondria"; "price rises" as "price is" |

Gemini Live kept every word in the browser exams. It adds punctuation mid-sentence ("in glucose.
And it happens…"), which the runtime joins back into one answer.

## Cost

### Prices used

The runtime prices each session with this table (`runtime/session_cost.py`). Prices were checked
on 2026-12-04; update the file when providers change them.

| Item | Price | Source |
| --- | --- | --- |
| Voxtral realtime speech-to-text | $0.008 per minute | [Mistral pricing](https://docs.mistral.ai/inference/pricing) |
| Gemini transcribe-live | $0.009 per minute | Vercel gateway listing (not yet on Google's page) |
| Gemini 3.1 Flash-Lite (brain) | $0.25 in / $1.50 out per 1M tokens | DARE's model table |
| Gemini 4 Live | $3.00 audio in / $12.00 audio out per 1M tokens | Google's 3.8 Live rates (4 Live is not on Google's page yet) |
| Kokoro voice, Whisper backup | $0 | Self-hosted |

### Per 10-minute session

Both 2.3-minute browser exams were measured, then scaled to 10 minutes:

| Runtime | Measured, 2.3 min | Estimated, 10 min |
| --- | --- | --- |
| Standard + Voxtral | not measured | about $0.08–0.09 (speech-to-text $0.080 + brain) |
| Standard + Gemini STT | $0.021 | about $0.09–0.10 (speech-to-text $0.090 + brain) |
| Gemini Live | $0.017 | about $0.15–0.50 |

Gemini Live has a wide range because Google bills each turn for the whole conversation so far,
not just the new audio. Earlier student and agent audio, and the system prompt, are billed again on
every turn, so cost grows with the number of turns rather than the minutes. The measured run shows
it: the student spoke for about 16 seconds (about 410 audio tokens), yet 1,810 audio input tokens
were billed. Twenty turns in 10 minutes works out to about $0.49. A full 10-minute session has not
been measured yet.

The runtime charges what Google reports for each turn (`usage_metadata`), so the wallet debit
follows the real bill whatever the turn count. Capping the remembered context (sliding-window
compression at a lower token limit) would cap the cost, but the examiner would forget earlier parts
of the exam.

### At 1,000 sessions a month

```mermaid
xychart-beta
    title "Monthly bill at 1,000 ten-minute sessions (USD, estimate)"
    x-axis ["Standard + Voxtral", "Standard + Gemini STT", "Gemini Live (few turns)", "Gemini Live (20 turns)"]
    y-axis "USD" 0 --> 550
    bar [85, 95, 150, 490]
```

| Runtime | 1,000 sessions | 10,000 sessions |
| --- | --- | --- |
| Standard + Voxtral | about $85 | about $850 |
| Standard + Gemini STT | about $95 | about $950 |
| Gemini Live | about $150–500 | about $1,500–5,000 |

## How a session's cost reaches DARE

The runtime adds up what each session used and prices it when the session ends. Socratic Bots
stores that cost and sends it with the transcript PDF it already uploads to DARE. DARE then records
a debit in the agent owner's wallet.

```mermaid
sequenceDiagram
    participant R as Voice runtime
    participant S as Socratic Bots backend
    participant D as DARE backend

    Note over R: Counts speech-to-text minutes and<br/>model tokens, prices them at session end
    R->>S: POST conversation-ended<br/>metrics.cost.totalUsd, items[]
    S->>S: Save VoiceConversation.cost_usd
    S->>D: POST /api/internal/upload/<br/>transcript PDF + cost_usd + tokens + model
    D->>D: Store the PDF in the owner's files
    D->>D: Debit owner's wallet<br/>source VOICE_USAGE, with tokens and model
```

What each service changed:

- **Runtime** (`runtime/session_cost.py`): counts the speech-to-text audio actually streamed and the
  token usage each model reports, then adds `metrics.cost` to the `conversation-ended` callback.
  The cost lists every item and any model without a price, and never guesses one.
- **Socratic Bots backend**: saves `VoiceConversation.cost_usd` and passes `cost_usd`,
  `cost_description`, `input_tokens`, `output_tokens` and `model_name` to `upload_file_internal`.
- **DARE backend**: `/api/internal/upload/` accepts those fields and calls
  `WalletService.record_voice_usage`, which stores the tokens and model on the transaction. That records a `VOICE_USAGE` debit that can go below zero,
  because the session has already happened.

Each wallet line explains itself: duration, runtime and what each part cost. For example:

> Voice session: Photosynthesis oral check · 2m 16s · Standard · speech-to-text
> gemini-3.5-transcribe-live 2.3 min $0.0208 · gemini-3.1-flash-lite 1,434 in / 93 out tokens $0.0005

> Voice session: Photosynthesis oral check · 0m 57s · Gemini Live · gemini-4-live 1,472 in / 516 out
> tokens $0.0077

### Known gaps

- Only completed sessions are charged, because the transcript upload only happens for those.
  Cancelled sessions (the student closes the tab) still used the providers but are not billed.
- If the upload to DARE fails, the cost is not retried. It remains saved in Socratic Bots.
- Gemini 4 Live and Gemini transcribe-live prices are not on Google's official page yet. Check
  them before relying on these numbers.
- Gemini Live must use a paid-tier key. On Google's free tier, request data can be used to improve
  Google's products, which rules it out for student exams.

## Decisions for the client

1. **Default runtime for new assignments.** Options: Standard + Voxtral (today, cheapest
   speech-to-text), Standard + Gemini STT (more accurate, about $0.01 more per session) or Gemini
   Live (fastest replies, but a preview and roughly 2 to 5 times the cost of Standard).
2. **Whether to bill cancelled sessions.** Today only completed sessions are charged.
3. **Whether to pilot Gemini Live** with one class before offering it widely, given it is a
   Google preview with no backup recognition.
