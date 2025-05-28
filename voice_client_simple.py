import asyncio
import json
import base64
import websockets
import os

class SimpleLumina:
    def __init__(self):
        self.openai_ws = None
        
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
            self.openai_ws = await websockets.connect(url, additional_headers=headers)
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
                "modalities": ["text"],  # Text only for now
                "instructions": instructions,
                "tools": self.tools,
                "tool_choice": "auto",
                "temperature": 0.7
            }
        }
        await self.openai_ws.send(json.dumps(session_config))
        print("🎯 Session configured with Lumina personality!")

    async def send_text_message(self, text):
        """Send a text message to the conversation"""
        await self.openai_ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": text}]
            }
        }))
        
        # Trigger response
        await self.openai_ws.send(json.dumps({
            "type": "response.create",
            "response": {"modalities": ["text"]}
        }))
        print("[DEBUG] Sent message and response.create")

    async def handle_tool_call(self, item):
        """Handle function calls by executing our MCP tools"""
        tool_name = item["name"]
        args = json.loads(item["arguments"])
        
        # Mock tool responses for testing
        responses = {
            "explain_concept": f"🌟 Let me explain {args.get('concept', 'that')}! It's when things work in a special way that helps us understand the world better. For example, if you asked about gravity, I'd tell you it's like an invisible force that pulls things down to Earth!",
            "fun_fact": f"✨ Here's a cool fact about {args.get('topic', 'that topic')}: Did you know that it has amazing properties that scientists love to study? There are so many interesting things to discover!"
        }
        
        response = responses.get(tool_name, f"I'm still learning about {tool_name}!")
        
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
            "type": "response.create",
            "response": {"modalities": ["text"]}
        }))

    async def listen(self):
        """Listen for OpenAI responses"""
        try:
            async for message in self.openai_ws:
                data = json.loads(message)
                
                if data["type"] == "response.text.delta":
                    # Print text response chunks
                    print(data["delta"], end="", flush=True)
                
                elif data["type"] == "response.text.done":
                    print()  # New line after complete response
                
                elif data["type"] == "response.output_item.done":
                    # Handle function calls
                    if "item" in data and data["item"]["type"] == "function_call":
                        print(f"\n🔧 Calling tool: {data['item']['name']}")
                        await self.handle_tool_call(data["item"])
                
                elif data["type"] == "session.created":
                    print("\n✅ Session created successfully!")
                
                elif data["type"] == "session.updated":
                    print("\n✅ Session updated successfully!")
                
                elif data["type"] == "error":
                    print(f"\n❌ Error: {data}")
                    
        except Exception as e:
            print(f"❌ Listen error: {e}")

    async def run(self):
        """Main conversation loop"""
        if not await self.connect():
            return
            
        print("\n🌟 Hi! I'm Lumina, your educational companion!")
        print("Type messages to chat, 'q' to quit")
        
        # Start listening for OpenAI responses
        listen_task = asyncio.create_task(self.listen())
        
        try:
            while True:
                # Run input in executor to not block the event loop
                user_input = await asyncio.get_event_loop().run_in_executor(
                    None, input, "\n💫 You: "
                )
                
                if user_input.lower() == 'q':
                    print("🌟 Goodbye! Keep learning!")
                    break
                
                if user_input.strip():
                    print("🌟 Lumina: ", end="", flush=True)
                    await self.send_text_message(user_input)
                    # Give time for response
                    await asyncio.sleep(0.1)
                    
        except KeyboardInterrupt:
            print("\n🌟 Goodbye!")
        finally:
            listen_task.cancel()
            if self.openai_ws:
                await self.openai_ws.close()

if __name__ == "__main__":
    client = SimpleLumina()
    asyncio.run(client.run()) 