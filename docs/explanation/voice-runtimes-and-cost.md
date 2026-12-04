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

| | Standard + Voxtral (current setup) | Standard + Gemini STT | Gemini Live |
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

### Measured sessions

Real browser exams on 2026-12-04, as charged to the owner's DARE wallet:

| Runtime | Length | Charged | Breakdown |
| --- | --- | --- | --- |
| Standard + Gemini STT | 37 s | $0.006123 | speech-to-text 0.662 min × $0.009 = $0.005958; brain 455 in / 34 out tokens = $0.000165 |
| Standard + Gemini STT | 2m 16s | $0.021330 | speech-to-text 2.3 min = $0.020832; brain 1,434 in / 93 out tokens = $0.000498 |
| Gemini Live | 36 s | $0.011208 | text 2,130 in / 217 out = $0.002575; audio 982 in / 474 out = $0.008634 |
| Gemini Live | 2m 18s | $0.016696 | text and audio tokens as Google reported them per turn |

Speech-to-text bills a few seconds more than the session length, because the microphone streams
from the moment the connection opens.

### Per 10-minute session

The 36-second sessions, scaled to a 10-minute exam of about 20 turns:

| Runtime | Straight ×16 scaling | Realistic 10 minutes | Where the money goes |
| --- | --- | --- | --- |
| Standard + Voxtral, at list price | — | **about $0.09** | speech-to-text 10.1 min × $0.008 = $0.081; brain about $0.008 |
| Standard + Voxtral, today (free Mistral plan) | — | **about $0.008** | brain only; Voxtral costs the organization nothing |
| Standard + Gemini STT | $0.10 | **about $0.10** | speech-to-text 10.1 min × $0.009 = $0.091; brain about $0.008 |
| Gemini Live | $0.19 | **about $0.29–0.45** | audio in about $0.23; audio out $0.04; text $0.02 |

Today's setup is Standard + Voxtral, and the organization's Mistral account is on a free plan, so
the only real cost is the brain model, about $0.008 per 10 minutes. The list-price row is what the
same setup costs once that plan ends.

The Standard runtime scales in a straight line: almost all of it is speech-to-text minutes. The
brain re-reads the conversation as text each turn (about 455 tokens at first, growing about 100 per
turn, so about 28,000 tokens over 20 replies), but text is cheap.

Gemini Live does not scale in a straight line. Google bills each turn for the whole conversation so
far, not just the new audio: earlier student and agent audio, and the system prompt, are billed
again on every turn. In the 36-second session each turn added about 360 audio tokens to the
conversation, and the same pattern predicts the 982 audio tokens billed there. Over 20 turns the
re-sent audio adds up to about 75,000 tokens ($0.23), plus about 3,300 tokens of agent voice
($0.04) and the system prompt re-sent each turn ($0.02): about $0.29. Students who talk 20–30
seconds per answer push it toward $0.45. A full 10-minute session has not been measured yet.

The runtime charges what Google reports for each turn (`usage_metadata`), so the wallet debit
follows the real bill whatever the turn count. Capping the remembered context (sliding-window
compression at a lower token limit) would cap the cost, but the examiner would forget earlier parts
of the exam.

### At 1,000 sessions a month

```mermaid
xychart-beta
    title "Monthly bill at 1,000 ten-minute sessions (USD, estimate)"
    x-axis ["Voxtral today (free plan)", "Voxtral (list price)", "Standard + Gemini STT", "Gemini Live (short answers)", "Gemini Live (long answers)"]
    y-axis "USD" 0 --> 500
    bar [8, 90, 100, 290, 450]
```

| Runtime | 1,000 sessions | 10,000 sessions |
| --- | --- | --- |
| Standard + Voxtral, today (free Mistral plan) | about $8 | about $80 |
| Standard + Voxtral, at list price | about $90 | about $900 |
| Standard + Gemini STT | about $100 | about $1,000 |
| Gemini Live | about $290–450 | about $2,900–4,500 |

At 10 minutes, Gemini Live costs about 3 to 4 times the Standard runtime, and the gap widens as
exams get longer. The Gemini rates are estimates until checked against the Google Cloud billing
console.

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
   Live (fastest replies, but a preview and about 3 to 4 times the cost of Standard at 10 minutes).
2. **Whether to bill cancelled sessions.** Today only completed sessions are charged.
3. **Whether to pilot Gemini Live** with one class before offering it widely, given it is a
   Google preview with no backup recognition.
4. **What to charge owners for Voxtral while the Mistral plan is free.** The runtime prices Voxtral
   at its list price ($0.008 per minute), so owners are charged about $0.08 per 10 minutes the
   organization does not pay today. Set its price to $0 in `runtime/session_cost.py` to charge only
   what the organization actually pays.
5. **Free-plan terms.** Check the Mistral free plan's rate limits and data-use terms before relying
   on it for student exams at scale.
