import asyncio
import json
import os
from contextlib import AsyncExitStack
from datetime import datetime, timedelta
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
        self.log_file = f"student_log_{datetime.now().strftime('%Y-%m-%d')}.txt"
        
        # Topic management
        self.current_topic = None
        self.topic_start_time = None
        self.topic_min_time = 300  # 5 minutes minimum per topic
        self.quiz_passed = False
        
    def log_activity(self, activity):
        """Log student activity with timestamp"""
        timestamp = datetime.now().strftime("%H:%M:%S")
        with open(self.log_file, "a") as f:
            f.write(f"[{timestamp}] {activity}\n")

    def start_topic(self, topic):
        """Start a new topic with time tracking"""
        self.current_topic = topic
        self.topic_start_time = datetime.now()
        self.quiz_passed = False
        self.log_activity(f"Started topic: {topic}")

    def can_move_to_next_topic(self):
        """Check if enough time spent and quiz passed"""
        if not self.topic_start_time:
            return True
        
        time_spent = (datetime.now() - self.topic_start_time).seconds
        time_ok = time_spent >= self.topic_min_time
        
        return time_ok and self.quiz_passed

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
            self.log_activity("Session started - Lumina connected")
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
            instructions += f"\n\nTODAY'S PLAN TO FOLLOW:\n{daily_plan}\n\nTeach thoroughly. Spend 5+ minutes per topic. Give quiz before moving on. Don't rush."
            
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
            self.log_activity(f"Low attention: {attention_score}% - Providing entertainment")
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
            self.log_activity(f"Good attention: {attention_score}%")

    async def attention_monitor_loop(self):
        """Periodic attention monitoring"""
        while True:
            await asyncio.sleep(self.attention_check_interval)
            await self.check_attention()

    async def handle_tool_call(self, item):
        """Handle function calls"""
        tool_name = item["name"]
        args = json.loads(item["arguments"])
        
        # Track topic changes and quiz results
        if tool_name == "create_quiz":
            topic = args.get("topic", "unknown")
            if topic != self.current_topic:
                self.start_topic(topic)
            
            # Mock quiz result
            quiz_score = random.randint(60, 100)
            if quiz_score >= 80:
                self.quiz_passed = True
                self.log_activity(f"Quiz passed: {quiz_score}% on {topic}")
            else:
                self.log_activity(f"Quiz failed: {quiz_score}% on {topic} - Need more practice")
        
        print(f"🔧 Calling: {tool_name}")
        self.log_activity(f"Tool used: {tool_name} - {args}")
        
        # Check if can move to next topic
        if not self.can_move_to_next_topic() and self.current_topic:
            time_left = self.topic_min_time - (datetime.now() - self.topic_start_time).seconds
            if time_left > 0:
                await self.send_text_message(f"Continue with {self.current_topic} for {time_left//60} more minutes. Take quiz when ready.")
        
        response = await self.execute_mcp_tool(tool_name, args)
        
        await self.openai_ws.send(json.dumps({
            "type": "conversation.item.create",
            "item": {"type": "function_call_output", "call_id": item["call_id"], "output": response}
        }))
        
        await self.openai_ws.send(json.dumps({
            "type": "response.create",
            "response": {"modalities": ["text"]}
        }))
        
        await asyncio.sleep(3)  # Slower execution for more thorough teaching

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
            self.log_activity("Autonomous teaching started")
            await self.send_text_message("Start with first topic. Teach thoroughly and give quiz.")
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
        print(f"📝 Logging to: {self.log_file}")
        print("Type messages to interact, 'q' to quit")
        
        listen_task = asyncio.create_task(self.listen())
        
        try:
            while True:
                user_input = await asyncio.get_event_loop().run_in_executor(None, input, "\n💫 You: ")
                
                if user_input.lower() == 'q':
                    print("🌟 Goodbye!")
                    self.log_activity("Session ended")
                    break
                
                if user_input.strip():
                    print("🌟 Lumina: ", end="", flush=True)
                    self.log_activity(f"User input: {user_input}")
                    await self.send_text_message(user_input)
                    await asyncio.sleep(0.5)  # Slower user interaction
                    
        except KeyboardInterrupt:
            print("\n🌟 Goodbye!")
            self.log_activity("Session interrupted")
        finally:
            listen_task.cancel()
            if self.openai_ws:
                await self.openai_ws.close()
            await self.exit_stack.aclose()

if __name__ == "__main__":
    client = LuminaWithMCP()
    asyncio.run(client.run()) 