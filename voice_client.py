import asyncio
import json
import base64
import websockets
import pyaudio
import threading
import os
from typing import Dict, Any

class VoiceLumina:
    def __init__(self):
        self.openai_ws = None
        self.audio = pyaudio.PyAudio()
        self.recording = False
        self.playing = False
        
        # Audio settings
        self.format = pyaudio.paInt16
        self.channels = 1
        self.rate = 24000
        self.chunk = 1024
        
        # Available tools from our MCP server
        self.tools = [
            {
                "type": "function",
                "name": "explain_concept",
                "description": "Explain any concept in simple, child-friendly terms",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "concept": {"type": "string", "description": "The concept to explain"},
                        "age_level": {"type": "string", "description": "Age level", "default": "elementary"}
                    },
                    "required": ["concept"]
                }
            },
            {
                "type": "function", 
                "name": "fun_fact",
                "description": "Share an interesting fun fact about any topic",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "topic": {"type": "string", "description": "The topic to get a fun fact about"}
                    },
                    "required": ["topic"]
                }
            }
        ]

    async def connect(self):
        """Connect to OpenAI Realtime API"""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("❌ OPENAI_API_KEY not set!")
            return False
            
        url = "wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview-2024-10-01"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "OpenAI-Beta": "realtime=v1"
        }
        
        try:
            self.openai_ws = await websockets.connect(url, extra_headers=headers)
            print("🌟 Connected to OpenAI Realtime API!")
            await self.setup_session()
            return True
        except Exception as e:
            print(f"❌ Connection failed: {e}")
            return False

    async def setup_session(self):
        """Setup session with Lumina's personality and tools"""
        with open("system_prompt.txt", "r") as f:
            instructions = f.read().strip()
            
        session_config = {
            "type": "session.update",
            "session": {
                "modalities": ["text", "audio"],
                "instructions": instructions,
                "voice": "alloy",
                "input_audio_format": "pcm16", 
                "output_audio_format": "pcm16",
                "turn_detection": {
                    "type": "server_vad",
                    "threshold": 0.5,
                    "prefix_padding_ms": 300,
                    "silence_duration_ms": 200
                },
                "tools": self.tools,
                "tool_choice": "auto",
                "temperature": 0.7
            }
        }
        await self.openai_ws.send(json.dumps(session_config))
        print("🎯 Session configured with Lumina personality!")

    def start_recording(self):
        """Start recording audio and send to OpenAI"""
        def record():
            stream = self.audio.open(
                format=self.format,
                channels=self.channels,
                rate=self.rate,
                input=True,
                frames_per_buffer=self.chunk
            )
            
            while self.recording:
                try:
                    data = stream.read(self.chunk, exception_on_overflow=False)
                    audio_b64 = base64.b64encode(data).decode()
                    
                    event = {
                        "type": "input_audio_buffer.append",
                        "audio": audio_b64
                    }
                    
                    asyncio.run_coroutine_threadsafe(
                        self.openai_ws.send(json.dumps(event)),
                        self.loop
                    )
                except Exception as e:
                    print(f"Recording error: {e}")
                    break
                    
            stream.stop_stream()
            stream.close()
        
        self.recording = True
        threading.Thread(target=record, daemon=True).start()

    def stop_recording(self):
        """Stop recording and commit audio buffer"""
        self.recording = False
        asyncio.create_task(self.openai_ws.send(json.dumps({
            "type": "input_audio_buffer.commit"
        })))

    def play_audio(self, audio_data):
        """Play audio response"""
        def play():
            stream = self.audio.open(
                format=self.format,
                channels=self.channels,
                rate=self.rate,
                output=True
            )
            stream.write(audio_data)
            stream.stop_stream()
            stream.close()
        
        threading.Thread(target=play, daemon=True).start()

    async def handle_tool_call(self, item):
        """Handle function calls by executing our MCP tools"""
        tool_name = item["name"]
        args = json.loads(item["arguments"])
        
        # Mock tool responses (replace with actual MCP calls later)
        responses = {
            "explain_concept": f"🌟 Let me explain {args.get('concept', 'that')}! It's a fascinating topic that works by...",
            "fun_fact": f"✨ Here's a cool fact about {args.get('topic', 'that topic')}: Did you know that..."
        }
        
        response = responses.get(tool_name, f"I don't know about {tool_name} yet!")
        
        # Send tool response back to conversation
        await self.openai_ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": item["call_id"],
                "output": response
            }
        }))
        
        # Trigger response generation
        await self.openai_ws.send(json.dumps({
            "type": "response.create"
        }))

    async def listen(self):
        """Listen for OpenAI responses"""
        try:
            async for message in self.openai_ws:
                data = json.loads(message)
                
                if data["type"] == "response.audio.delta":
                    # Play audio chunk
                    audio_data = base64.b64decode(data["delta"])
                    self.play_audio(audio_data)
                
                elif data["type"] == "response.output_item.done":
                    # Handle function calls
                    if "item" in data and data["item"]["type"] == "function_call":
                        await self.handle_tool_call(data["item"])
                
                elif data["type"] == "session.created":
                    print("✅ Session created successfully!")
                
                elif data["type"] == "error":
                    print(f"❌ Error: {data}")
                    
        except Exception as e:
            print(f"❌ Listen error: {e}")

    async def run(self):
        """Main conversation loop"""
        self.loop = asyncio.get_event_loop()
        
        if not await self.connect():
            return
            
        print("\n🌟 Hi! I'm Lumina, your voice companion!")
        print("🎤 Press SPACE to talk, ENTER to stop talking, 'q' to quit")
        
        # Start listening for OpenAI responses
        listen_task = asyncio.create_task(self.listen())
        
        try:
            while True:
                user_input = input("\n💫 Press SPACE then speak: ")
                
                if user_input.lower() == 'q':
                    print("🌟 Goodbye! Keep learning!")
                    break
                
                if user_input == ' ':
                    print("🎤 Listening... (press ENTER when done)")
                    self.start_recording()
                    
                    # Wait for user to press enter
                    input()
                    self.stop_recording()
                    print("🤔 Lumina is thinking...")
                    
        except KeyboardInterrupt:
            print("\n🌟 Goodbye!")
        finally:
            listen_task.cancel()
            if self.openai_ws:
                await self.openai_ws.close()

if __name__ == "__main__":
    client = VoiceLumina()
    asyncio.run(client.run()) 