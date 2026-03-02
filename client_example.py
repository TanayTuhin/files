"""
Example WebSocket client for the Real-Time Chat Transcriber.
Run the server first:  uvicorn main:app --reload
Then run this client: python client_example.py
"""

import asyncio
import json
import websockets


async def text_client():
    """Sends text messages and receives streaming AI responses."""
    session_id = "demo-session"
    uri = f"ws://localhost:8000/ws/text/{session_id}"

    async with websockets.connect(uri) as ws:
        print("Connected to text WebSocket")

        # Send a message
        await ws.send(json.dumps({"type": "message", "text": "Hello! What is the capital of France?"}))

        # Receive streaming response
        async for raw in ws:
            msg = json.loads(raw)
            match msg["type"]:
                case "connected":
                    print(f"[Server] Session ready: {msg['session_id']}")
                case "ack":
                    print(f"[Ack] You said: {msg['text']}")
                case "ai_chunk":
                    print(msg["chunk"], end="", flush=True)
                case "ai_done":
                    print("\n[Done]")
                    break
                case "error":
                    print(f"[Error] {msg['message']}")
                    break


async def audio_client_demo():
    """
    Shows how to stream raw PCM audio.
    In a real app, capture mic audio with `sounddevice` or `pyaudio`
    and send 16-bit mono PCM frames.
    """
    import wave, os

    session_id = "audio-session"
    uri = f"ws://localhost:8000/ws/audio/{session_id}"

    # ── Simulate with a real wav file ─────────────────────────────────────────
    WAV_PATH = "sample.wav"   # put a 16kHz mono 16-bit WAV here
    if not os.path.exists(WAV_PATH):
        print("No sample.wav found — skipping audio demo.")
        return

    async with websockets.connect(uri) as ws:
        print("Connected to audio WebSocket")

        # Send config
        await ws.send(json.dumps({"type": "config", "sample_rate": 16000}))

        # Stream audio in 4096-byte chunks
        with wave.open(WAV_PATH, "rb") as wf:
            while chunk := wf.readframes(2048):   # 2048 frames = 4096 bytes
                await ws.send(chunk)
                await asyncio.sleep(0.05)         # simulate real-time pacing

        # Flush remaining buffer
        await ws.send(json.dumps({"type": "flush"}))

        # Receive transcript + AI response
        async for raw in ws:
            if isinstance(raw, bytes):
                continue
            msg = json.loads(raw)
            match msg["type"]:
                case "transcript":
                    print(f"[Transcript] {msg['text']}")
                case "ai_chunk":
                    print(msg["chunk"], end="", flush=True)
                case "ai_done":
                    print("\n[AI Done]")
                    break
                case "error":
                    print(f"[Error] {msg['message']}")
                    break


if __name__ == "__main__":
    asyncio.run(text_client())
