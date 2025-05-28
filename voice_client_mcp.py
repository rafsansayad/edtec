import asyncio
import json
import os
from contextlib import AsyncExitStack
from datetime import datetime
import random
import websockets
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

class LuminaWithMCP:
    def __init__(self):
        self.openai_ws = None
        self.session = None
        self.exit_stack = AsyncExitStack()
        self.available_tools = []
        self.attention_check_interval = 120  # 2 minutes
        self.low_attention_threshold = 60
        
    def load_daily_plan(self):
        """Load today's plan if exists"""
        today = datetime.now().strftime("%Y-%m-%d")
        filename = f"daily_plan_{today}.txt"
        try:
            with open(filename, "r") as f:
                return f.read()
        except FileNotFoundError:
            return None

    async def connect_to_mcp(self, server_script="server.py"):
        """Connect to MCP server"""
        server_params = StdioServerParameters(command="python", args=[server_script], env=None)
        
        try:
            stdio_transport = await self.exit_stack.enter_async_context(stdio_client(server_params))
            stdio, write = stdio_transport
            self.session = await self.exit_stack.enter_async_context(ClientSession(stdio, write))
            
            init_result = await self.session.initialize()
            print(f"🔗 Connected to MCP: {init_result.serverInfo.name}")
            
            tools_response = await self.session.list_tools()
            self.available_tools = tools_response.tools
            print(f"🛠️ Loaded {len(self.available_tools)} tools")
            return True
        except Exception as e:
            print(f"❌ MCP failed: {e}")
            return False

    def convert_mcp_tools_to_realtime(self):
        """Convert MCP tools to Realtime format"""
        return [{"type": "function", "name": tool.name, "description": tool.description, "parameters": tool.inputSchema} for tool in self.available_tools]

    async def connect_to_realtime(self):
        """Connect to OpenAI Realtime API"""
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("❌ OPENAI_API_KEY not set!")
            return False
            
        url = "wss://api.openai.com/v1/realtime?model=gpt-4o-realtime-preview-2024-10-01"
        headers = {"Authorization": f"Bearer {api_key}", "OpenAI-Beta": "realtime=v1"}
        
        try:
            self.openai_ws = await websockets.connect(url, additional_headers=headers)
            print("🌟 Connected to OpenAI Realtime!")
            await self.setup_session()
            return True
        except Exception as e:
            print(f"❌ Realtime failed: {e}")
            return False

    async def setup_session(self):
        """Setup session with tools and daily plan"""
        with open("system_prompt.txt", "r") as f:
            instructions = f.read().strip()
        
        # Add daily plan context
        daily_plan = self.load_daily_plan()
        if daily_plan:
            instructions += f"\n\nTODAY'S PLAN TO FOLLOW:\n{daily_plan}\n\nStart teaching autonomously. Check attention every 2 minutes and provide entertainment if needed."
            
        config = {
            "type": "session.update",
            "session": {
                "modalities": ["text"],
                "instructions": instructions,
                "tools": self.convert_mcp_tools_to_realtime(),
                "tool_choice": "auto",
                "temperature": 0.7
            }
        }
        await self.openai_ws.send(json.dumps(config))
        print("🎯 Session configured with daily plan!")

    async def execute_mcp_tool(self, tool_name, arguments):
        """Execute MCP tool"""
        try:
            result = await self.session.call_tool(tool_name, arguments)
            return result.content[0].text if hasattr(result, 'content') and result.content else str(result)
        except Exception as e:
            return f"Error: {str(e)}"

    async def check_attention(self):
        """Check attention and provide entertainment if low"""
        print("👁️ Checking attention...")
        attention_score = random.randint(40, 100)  # Mock attention score
        
        if attention_score < self.low_attention_threshold:
            print(f"⚠️ Low attention detected: {attention_score}%")
            entertainment_options = [
                "Let's watch a fun space video!",
                "Time for an animal fact game!",
                "Let's build something with blocks!",
                "How about a quick movement break?"
            ]
            entertainment = random.choice(entertainment_options)
            await self.send_text_message(f"Attention is low ({attention_score}%). {entertainment}")
        else:
            print(f"✅ Good attention: {attention_score}%")

    async def attention_monitor_loop(self):
        """Periodic attention monitoring"""
        while True:
            await asyncio.sleep(self.attention_check_interval)
            await self.check_attention()

    async def handle_tool_call(self, item):
        """Handle function calls"""
        tool_name = item["name"]
        args = json.loads(item["arguments"])
        
        print(f"🔧 Calling: {tool_name}")
        response = await self.execute_mcp_tool(tool_name, args)
        
        await self.openai_ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {"type": "function_call_output", "call_id": item["call_id"], "output": response}
        }))
        
        await self.openai_ws.send(json.dumps({
            "type": "response.create",
            "response": {"modalities": ["text"]}
        }))
        
        await asyncio.sleep(2)  # Slow down tool execution

    async def send_text_message(self, text):
        """Send text message"""
        await self.openai_ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
        }))
        
        await self.openai_ws.send(json.dumps({
            "type": "response.create",
            "response": {"modalities": ["text"]}
        }))

    async def start_autonomous_teaching(self):
        """Start autonomous teaching based on daily plan"""
        daily_plan = self.load_daily_plan()
        if daily_plan:
            print("🎓 Starting autonomous teaching...")
            await self.send_text_message("Start today's lesson plan")
            # Start attention monitoring
            asyncio.create_task(self.attention_monitor_loop())
        else:
            print("📝 No daily plan found. Generate one first.")

    async def listen(self):
        """Listen for responses"""
        try:
            async for message in self.openai_ws:
                data = json.loads(message)
                
                if data["type"] == "response.text.delta":
                    print(data["delta"], end="", flush=True)
                elif data["type"] == "response.text.done":
                    print()
                    await asyncio.sleep(1)  # Slow down responses
                elif data["type"] == "response.output_item.done":
                    if "item" in data and data["item"]["type"] == "function_call":
                        await self.handle_tool_call(data["item"])
                elif data["type"] == "session.created":
                    print("\n✅ Session created!")
                elif data["type"] == "session.updated":
                    print("\n✅ Session updated!")
                    await self.start_autonomous_teaching()
                elif data["type"] == "error":
                    print(f"\n❌ Error: {data}")
                    
        except Exception as e:
            print(f"❌ Listen error: {e}")

    async def run(self):
        """Main loop"""
        print("🔗 Connecting to MCP...")
        if not await self.connect_to_mcp():
            return
            
        print("🌐 Connecting to OpenAI...")
        if not await self.connect_to_realtime():
            return
            
        print(f"\n🌟 Lumina ready! Following today's plan...")
        print("Type messages to interact, 'q' to quit")
        
        listen_task = asyncio.create_task(self.listen())
        
        try:
            while True:
                user_input = await asyncio.get_event_loop().run_in_executor(None, input, "\n💫 You: ")
                
                if user_input.lower() == 'q':
                    print("🌟 Goodbye!")
                    break
                
                if user_input.strip():
                    print("🌟 Lumina: ", end="", flush=True)
                    await self.send_text_message(user_input)
                    await asyncio.sleep(0.5)  # Slower user interaction
                    
        except KeyboardInterrupt:
            print("\n🌟 Goodbye!")
        finally:
            listen_task.cancel()
            if self.openai_ws:
                await self.openai_ws.close()
            await self.exit_stack.aclose()

if __name__ == "__main__":
    client = LuminaWithMCP()
    asyncio.run(client.run()) 