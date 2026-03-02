# Real-Time Chat Transcriber — FastAPI Backend

A WebSocket-powered backend that **listens to audio in real time**, transcribes it, and **streams AI responses** as they are generated.

---

## Architecture

```
Browser / Client App
        │
        │  WebSocket (binary PCM audio  OR  text messages)
        ▼
FastAPI Backend  (main.py)
  ├── /ws/text/{session_id}    ← text input → Claude streaming response
  └── /ws/audio/{session_id}   ← raw PCM   → Whisper STT → Claude streaming response

REST endpoints
  POST   /sessions                 create a session
  GET    /sessions/{id}/transcript full transcript
  GET    /sessions/{id}/history    chat history
  DELETE /sessions/{id}            delete session
  GET    /health
```

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Set environment variables

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
export OPENAI_API_KEY="sk-..."        # only if using Whisper API for STT
```

Or create a `.env` file and load it with `python-dotenv`.

### 3. Choose your STT engine

Open `main.py` and find `transcribe_audio()`.  Pick **one**:

| Option | Requires | Quality |
|--------|----------|---------|
| **OpenAI Whisper API** | `OPENAI_API_KEY` | High, cloud |
| **faster-whisper (local)** | GPU/CPU | High, offline |

Uncomment the relevant block inside `transcribe_audio()`.

### 4. Run the server

```bash
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Interactive API docs: http://localhost:8000/docs

---

## WebSocket Protocol

### `/ws/text/{session_id}` — Text channel

**Client → Server**
```json
{"type": "message",    "text": "Hello!"}
{"type": "transcript", "text": "Voice-to-text result"}
{"type": "ping"}
```

**Server → Client**
```json
{"type": "connected", "session_id": "..."}
{"type": "ack",       "text": "..."}
{"type": "ai_chunk",  "chunk": "token..."}
{"type": "ai_done",   "full_response": "..."}
{"type": "pong"}
{"type": "error",     "message": "..."}
```

### `/ws/audio/{session_id}` — Audio channel

Send raw **16-bit PCM, mono, 16 kHz** binary frames.  
Optionally send JSON control frames:

```json
{"type": "config", "sample_rate": 16000}
{"type": "flush"}   ← force transcription immediately
{"type": "ping"}
```

Server sends the same events as the text channel plus:
```json
{"type": "transcript", "text": "transcribed speech..."}
```

---

## Capturing Microphone Audio (Frontend / Python)

**Browser (JavaScript)**
```js
const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
const ws = new WebSocket("ws://localhost:8000/ws/audio/my-session");
// use AudioWorklet or ScriptProcessor to stream PCM chunks
```

**Python client**
```python
import sounddevice as sd

def callback(indata, frames, time, status):
    ws.send(indata.tobytes())   # async send in your event loop

with sd.InputStream(samplerate=16000, channels=1, dtype='int16', callback=callback):
    asyncio.run(main())
```

---

## Extending

- **Diarization** — add `pyannote.audio` to label who is speaking.  
- **Persistent storage** — swap the in-memory `sessions` dict for PostgreSQL / Redis.  
- **Auth** — add JWT middleware to protect WebSocket endpoints.  
- **Multiple rooms** — session IDs already act as room keys; broadcast to multiple clients easily.
