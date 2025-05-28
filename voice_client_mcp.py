import asyncio
import json
import os
from contextlib import AsyncExitStack

import websockets
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

class LuminaWithMCP:
    def __init__(self):
        self.openai_ws = None
        
        # MCP client components
        self.session = None
        self.exit_stack = AsyncExitStack()
        self.available_tools = []
        
    async def connect_to_mcp(self, server_script="server.py"):
        """Connect to MCP server"""
        server_params = StdioServerParameters(
            command="python",
            args=[server_script],
            env=None
        )
        
        try:
            stdio_transport = await self.exit_stack.enter_async_context(stdio_client(server_params))
            stdio, write = stdio_transport
            self.session = await self.exit_stack.enter_async_context(ClientSession(stdio, write))
            
            # Initialize the session
            init_result = await self.session.initialize()
            print(f"🔗 Connected to MCP server: {init_result.serverInfo.name}")
            
            # Get available tools
            tools_response = await self.session.list_tools()
            self.available_tools = tools_response.tools
            print(f"🛠️ Loaded {len(self.available_tools)} tools from MCP")
            
            return True
        except Exception as e:
            print(f"❌ MCP connection failed: {e}")
            return False

    def convert_mcp_tools_to_realtime(self):
        """Convert MCP tools to Realtime API format"""
        realtime_tools = []
        for tool in self.available_tools:
            realtime_tool = {
                "type": "function",
                "name": tool.name,
                "description": tool.description,
                "parameters": tool.inputSchema
            }
            realtime_tools.append(realtime_tool)
        return realtime_tools

    async def connect_to_realtime(self):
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
            print(f"❌ Realtime connection failed: {e}")
            return False

    async def setup_session(self):
        """Setup session with Lumina's personality and MCP tools"""
        with open("system_prompt.txt", "r") as f:
            instructions = f.read().strip()
            
        # Convert MCP tools to Realtime format
        realtime_tools = self.convert_mcp_tools_to_realtime()
        
        session_config = {
            "type": "session.update",
            "session": {
                "modalities": ["text"],
                "instructions": instructions,
                "tools": realtime_tools,
                "tool_choice": "auto",
                "temperature": 0.7
            }
        }
        await self.openai_ws.send(json.dumps(session_config))
        print("🎯 Session configured with Lumina personality and MCP tools!")

    async def execute_mcp_tool(self, tool_name, arguments):
        """Execute tool via MCP server"""
        try:
            result = await self.session.call_tool(tool_name, arguments)
            # Extract text content from MCP response
            if hasattr(result, 'content') and result.content:
                return result.content[0].text
            else:
                return str(result)
        except Exception as e:
            return f"Error executing {tool_name}: {str(e)}"

    async def handle_tool_call(self, item):
        """Handle function calls by executing MCP tools"""
        tool_name = item["name"]
        args = json.loads(item["arguments"])
        
        print(f"🔧 Calling MCP tool: {tool_name}")
        
        # Execute via MCP server
        response = await self.execute_mcp_tool(tool_name, args)
        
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

    async def listen(self):
        """Listen for OpenAI responses"""
        try:
            async for message in self.openai_ws:
                data = json.loads(message)
                
                if data["type"] == "response.text.delta":
                    print(data["delta"], end="", flush=True)
                
                elif data["type"] == "response.text.done":
                    print()
                
                elif data["type"] == "response.output_item.done":
                    if "item" in data and data["item"]["type"] == "function_call":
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
        # Connect to both MCP and Realtime API
        print("🔗 Connecting to MCP server...")
        if not await self.connect_to_mcp():
            return
            
        print("🌐 Connecting to OpenAI Realtime API...")
        if not await self.connect_to_realtime():
            return
            
        print("\n🌟 Hi! I'm Lumina with real educational tools!")
        print("Type messages to chat, 'q' to quit")
        print(f"Available tools: {[tool.name for tool in self.available_tools]}")
        
        # Start listening for OpenAI responses
        listen_task = asyncio.create_task(self.listen())
        
        try:
            while True:
                user_input = await asyncio.get_event_loop().run_in_executor(
                    None, input, "\n💫 You: "
                )
                
                if user_input.lower() == 'q':
                    print("🌟 Goodbye! Keep learning!")
                    break
                
                if user_input.strip():
                    print("🌟 Lumina: ", end="", flush=True)
                    await self.send_text_message(user_input)
                    await asyncio.sleep(0.1)
                    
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