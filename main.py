"""
Real-Time Chat Transcriber Backend
FastAPI + WebSocket + OpenAI Whisper (STT) + Claude/OpenAI (AI Responses)
Python 3.13.5 compatible
"""

import asyncio
import base64
import json
import os
import tempfile
import wave
from collections import deque
from datetime import datetime
from typing import Optional

import anthropic
import numpy as numpy 
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

# ── Optional: if you want OpenAI Whisper for STT ──────────────────────────────
# pip install openai
# import openai

app = FastAPI(title="Real-Time Chat Transcriber", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],          # Restrict in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Clients ────────────────────────────────────────────────────────────────────
anthropic_client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY", ""))
# openai_client = openai.AsyncOpenAI(api_key=os.getenv("OPENAI_API_KEY", ""))

# ── In-memory store (replace with a real DB for production) ───────────────────
sessions: dict[str, dict] = {}          # session_id → {history, transcript}
connected_clients: dict[str, WebSocket] = {}


# ── Pydantic Models ────────────────────────────────────────────────────────────
class TextMessage(BaseModel):
    session_id: str
    text: str
    role: str = "user"             # "user" | "assistant"


class SessionCreate(BaseModel):
    session_id: Optional[str] = None
    system_prompt: Optional[str] = None


# ── Helper: Transcribe audio bytes via OpenAI Whisper ─────────────────────────
async def transcribe_audio(audio_bytes: bytes, sample_rate: int = 16000) -> str:
    """
    Transcribes raw PCM audio bytes using OpenAI Whisper API.
    Swap this with a local Whisper model if you prefer offline transcription.
    """
    # Write to a temp .wav file
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        with wave.open(tmp_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)          # 16-bit PCM
            wf.setframerate(sample_rate)
            wf.writeframes(audio_bytes)

        # ── Option A: OpenAI Whisper (recommended) ─────────────────────────
        # with open(tmp_path, "rb") as f:
        #     transcript = await openai_client.audio.transcriptions.create(
        #         model="whisper-1", file=f
        #     )
        # return transcript.text

        # ── Option B: local faster-whisper (no API key required) ──────────
        # pip install faster-whisper
        # from faster_whisper import WhisperModel
        # model = WhisperModel("base")
        # segments, _ = model.transcribe(tmp_path)
        # return " ".join(s.text for s in segments)

        # ── Placeholder (replace with A or B above) ────────────────────────
        return "[transcription placeholder — wire up Whisper here]"

    finally:
        os.unlink(tmp_path)


# ── Helper: Stream AI response via Claude ─────────────────────────────────────
async def get_ai_response_stream(
    session_id: str,
    user_text: str,
    websocket: WebSocket,
):
    """Streams Claude's response back over the WebSocket token by token."""
    session = sessions.setdefault(session_id, {"history": [], "transcript": []})
    history = session["history"]

    history.append({"role": "user", "content": user_text})

    system_prompt = session.get(
        "system_prompt",
        (
            "You are a helpful real-time conversation assistant. "
            "Keep responses concise and conversational. "
            "You are transcribing and responding to a live audio conversation."
        ),
    )

    full_response = ""

    try:
        with anthropic_client.messages.stream(
            model="claude-sonnet-4-20250514",
            max_tokens=512,
            system=system_prompt,
            messages=history,
        ) as stream:
            for text_chunk in stream.text_stream:
                full_response += text_chunk
                await websocket.send_json(
                    {
                        "type": "ai_chunk",
                        "session_id": session_id,
                        "chunk": text_chunk,
                        "timestamp": datetime.utcnow().isoformat(),
                    }
                )

        history.append({"role": "assistant", "content": full_response})

        await websocket.send_json(
            {
                "type": "ai_done",
                "session_id": session_id,
                "full_response": full_response,
                "timestamp": datetime.utcnow().isoformat(),
            }
        )

    except Exception as exc:
        await websocket.send_json({"type": "error", "message": str(exc)})


# ══════════════════════════════════════════════════════════════════════════════
# REST Endpoints
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/sessions", summary="Create a new chat session")
async def create_session(body: SessionCreate):
    import uuid

    sid = body.session_id or str(uuid.uuid4())
    if sid in sessions:
        raise HTTPException(400, "Session already exists")

    sessions[sid] = {
        "history": [],
        "transcript": [],
        "system_prompt": body.system_prompt,
        "created_at": datetime.utcnow().isoformat(),
    }
    return {"session_id": sid}


@app.get("/sessions/{session_id}/transcript", summary="Get full transcript for a session")
async def get_transcript(session_id: str):
    if session_id not in sessions:
        raise HTTPException(404, "Session not found")
    return {"session_id": session_id, "transcript": sessions[session_id]["transcript"]}


@app.get("/sessions/{session_id}/history", summary="Get chat history for a session")
async def get_history(session_id: str):
    if session_id not in sessions:
        raise HTTPException(404, "Session not found")
    return {"session_id": session_id, "history": sessions[session_id]["history"]}


@app.delete("/sessions/{session_id}", summary="Delete a session")
async def delete_session(session_id: str):
    sessions.pop(session_id, None)
    return {"deleted": session_id}


@app.get("/health")
async def health():
    return {"status": "ok", "sessions_active": len(sessions)}


# ══════════════════════════════════════════════════════════════════════════════
# WebSocket — Text-based transcription + AI responses
# ══════════════════════════════════════════════════════════════════════════════

@app.websocket("/ws/text/{session_id}")
async def ws_text(websocket: WebSocket, session_id: str):
    """
    WebSocket for text messages.

    Client sends JSON:
        {"type": "message", "text": "Hello, how are you?"}
        {"type": "transcript", "text": "Transcribed speech here"}   ← from client-side STT
        {"type": "ping"}

    Server sends JSON:
        {"type": "ai_chunk", "chunk": "..."}       ← streaming token
        {"type": "ai_done",  "full_response": "..."}
        {"type": "ack",      "text": "..."}
        {"type": "pong"}
        {"type": "error",    "message": "..."}
    """
    await websocket.accept()
    connected_clients[session_id] = websocket

    if session_id not in sessions:
        sessions[session_id] = {"history": [], "transcript": [], "system_prompt": None}

    await websocket.send_json({"type": "connected", "session_id": session_id})

    try:
        while True:
            raw = await websocket.receive_text()
            data = json.loads(raw)
            msg_type = data.get("type", "message")

            if msg_type == "ping":
                await websocket.send_json({"type": "pong"})
                continue

            if msg_type in ("message", "transcript"):
                text = data.get("text", "").strip()
                if not text:
                    continue

                # Store in transcript
                entry = {
                    "role": "user",
                    "text": text,
                    "source": msg_type,
                    "timestamp": datetime.utcnow().isoformat(),
                }
                sessions[session_id]["transcript"].append(entry)

                await websocket.send_json({"type": "ack", "text": text})

                # Stream AI response
                await get_ai_response_stream(session_id, text, websocket)

    except WebSocketDisconnect:
        connected_clients.pop(session_id, None)
    except Exception as exc:
        await websocket.send_json({"type": "error", "message": str(exc)})
        connected_clients.pop(session_id, None)


# ══════════════════════════════════════════════════════════════════════════════
# WebSocket — Audio-based transcription + AI responses
# ══════════════════════════════════════════════════════════════════════════════

@app.websocket("/ws/audio/{session_id}")
async def ws_audio(websocket: WebSocket, session_id: str):
    """
    WebSocket for raw PCM audio streaming.

    Client sends binary frames of 16-bit PCM audio (mono, 16 kHz).
    When enough audio accumulates (VAD threshold or silence), it is
    transcribed and then passed to the AI.

    Client can also send JSON control frames:
        {"type": "config", "sample_rate": 16000}
        {"type": "flush"}    ← force transcription of buffered audio
        {"type": "ping"}

    Server responds the same as /ws/text plus:
        {"type": "transcript", "text": "..."}   ← transcription result
    """
    await websocket.accept()
    connected_clients[f"audio_{session_id}"] = websocket

    if session_id not in sessions:
        sessions[session_id] = {"history": [], "transcript": [], "system_prompt": None}

    await websocket.send_json({"type": "connected", "session_id": session_id})

    sample_rate = 16000
    audio_buffer = bytearray()
    CHUNK_THRESHOLD = sample_rate * 2 * 3   # 3 seconds of 16-bit mono audio

    try:
        while True:
            message = await websocket.receive()

            # ── Control / JSON frame ──────────────────────────────────────
            if "text" in message:
                data = json.loads(message["text"])
                cmd = data.get("type")

                if cmd == "ping":
                    await websocket.send_json({"type": "pong"})

                elif cmd == "config":
                    sample_rate = data.get("sample_rate", 16000)
                    CHUNK_THRESHOLD = sample_rate * 2 * 3
                    await websocket.send_json({"type": "config_ack", "sample_rate": sample_rate})

                elif cmd == "flush" and audio_buffer:
                    transcript_text = await transcribe_audio(bytes(audio_buffer), sample_rate)
                    audio_buffer.clear()
                    if transcript_text.strip():
                        await websocket.send_json(
                            {
                                "type": "transcript",
                                "text": transcript_text,
                                "timestamp": datetime.utcnow().isoformat(),
                            }
                        )
                        sessions[session_id]["transcript"].append(
                            {"role": "user", "text": transcript_text, "timestamp": datetime.utcnow().isoformat()}
                        )
                        await get_ai_response_stream(session_id, transcript_text, websocket)

            # ── Binary audio frame ────────────────────────────────────────
            elif "bytes" in message:
                audio_buffer.extend(message["bytes"])

                if len(audio_buffer) >= CHUNK_THRESHOLD:
                    transcript_text = await transcribe_audio(bytes(audio_buffer), sample_rate)
                    audio_buffer.clear()

                    if transcript_text.strip():
                        await websocket.send_json(
                            {
                                "type": "transcript",
                                "text": transcript_text,
                                "timestamp": datetime.utcnow().isoformat(),
                            }
                        )
                        sessions[session_id]["transcript"].append(
                            {
                                "role": "user",
                                "text": transcript_text,
                                "timestamp": datetime.utcnow().isoformat(),
                            }
                        )
                        await get_ai_response_stream(session_id, transcript_text, websocket)

    except WebSocketDisconnect:
        connected_clients.pop(f"audio_{session_id}", None)
    except Exception as exc:
        await websocket.send_json({"type": "error", "message": str(exc)})
        connected_clients.pop(f"audio_{session_id}", None)
