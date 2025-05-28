# ============================================================
# Dependencies
# ============================================================

import os
import logging
import dotenv
from mcp.types import (
    Resource,
    Tool,
    TextContent,
    ImageContent,
    EmbeddedResource,
    GetPromptResult,
    Prompt,
    PromptMessage,
    PromptArgument
)
from mcp.server import Server, NotificationOptions
from mcp.server.models import InitializationOptions
import mcp.server.stdio
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
import glob
from importlib import metadata
from langchain_community.document_loaders import PyPDFLoader

# ============================================================
# Logging
# ============================================================

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mcp-edtec")

# ============================================================
# Environment Variables
# ============================================================

# Load environment variables from .env file
dotenv.load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# ============================================================
# Initialize server
# ============================================================

server = Server("mcp-educational-assistant")

# ============================================================
# Initialize ChromaDB client
# ============================================================

client = None
embedding_function = None
collection = None

try:
    client = chromadb.PersistentClient(path="./chroma_db")
    logger.info("Successfully connected to ChromaDB")
    
    # Initialize OpenAI embedding function
    if OPENAI_API_KEY:
        embedding_function = OpenAIEmbeddingFunction(
            api_key=OPENAI_API_KEY,
            model_name="text-embedding-3-small"
        )
        logger.info("Successfully initialized OpenAI embedding function")
        
        # Get the collection
        collection = client.get_collection(
            name="pdf_collection",
            embedding_function=embedding_function
        )
        logger.info(f"Successfully connected to collection with {collection.count()} documents")
    else:
        logger.warning("OpenAI API key is not set - embedding function not initialized")
except Exception as e:
    logger.error(f"Error initializing components: {e}")

# ============================================================
# Format search result helper function for query_document tool
# ============================================================
def format_search_result(document: str, distance: float, metadata: dict[str, object] = None) -> str:
    """Format a search result into a readable string."""
    result = f"Score: {1 - distance:.4f} (closer to 1 is better)\n"
    
    if metadata:
        page_num = metadata.get('page', 'Unknown')
        result += f"Page: {page_num}\n"
    
    result += f"Content: {document}"
    return result

# ============================================================
# List available tools in the server
# ============================================================
@server.list_tools()
async def handle_list_tools() -> list[Tool]:
    """List available tools in the server."""
    return [
        Tool(
            name="create_quiz",
            description="Create quiz questions",
            inputSchema={
                "type": "object",
                "properties": {
                    "topic": {"type": "string", "description": "Quiz topic"},
                    "num_questions": {"type": "integer", "description": "Number of questions (1-5)", "default": 3}
                },
                "required": ["topic"]
            }
        ),
        Tool(
            name="canvas_video",
            description="Generate video content",
            inputSchema={
                "type": "object",
                "properties": {
                    "concept": {"type": "string", "description": "Concept to visualize"},
                    "video_type": {"type": "string", "description": "Video type: animation, diagram, story", "default": "animation"},
                    "duration": {"type": "integer", "description": "Duration in seconds", "default": 30}
                },
                "required": ["concept"]
            }
        ),
        Tool(
            name="notepad",
            description="Create notes and plans",
            inputSchema={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "description": "Action: write_note, create_checklist, make_plan"},
                    "content": {"type": "string", "description": "Content for the note/checklist/plan"},
                    "title": {"type": "string", "description": "Title"}
                },
                "required": ["action", "content"]
            }
        ),
        Tool(
            name="attention_monitor",
            description="Monitor attention",
            inputSchema={
                "type": "object",
                "properties": {
                    "action": {"type": "string", "description": "Action: start_monitoring, check_attention, get_report"},
                    "duration": {"type": "integer", "description": "Monitoring duration in minutes", "default": 10}
                },
                "required": ["action"]
            }
        ),
        Tool(
            name="parent_notify",
            description="Send parent notifications",
            inputSchema={
                "type": "object",
                "properties": {
                    "message_type": {"type": "string", "description": "Message type: progress_update, alert, achievement"},
                    "message": {"type": "string", "description": "Message content"},
                    "urgency": {"type": "string", "description": "Urgency: low, medium, high", "default": "low"}
                },
                "required": ["message_type", "message"]
            }
        ),
        Tool(
            name="analyzer_llm",
            description="Analyze learning patterns",
            inputSchema={
                "type": "object",
                "properties": {
                    "analysis_type": {"type": "string", "description": "Analysis type: learning_pattern, intervention_needed, long_term_plan"},
                    "data_timeframe": {"type": "string", "description": "Timeframe: daily, weekly, monthly", "default": "weekly"}
                },
                "required": ["analysis_type"]
            }
        ),
        Tool(
            name="rag_autism_adhd",
            description="Access autism/ADHD knowledge",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Question about learning strategies, autism, or ADHD"},
                    "condition": {"type": "string", "description": "Condition: autism, adhd, general", "default": "general"}
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="python_runner",
            description="Execute Python code",
            inputSchema={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute"},
                    "code_type": {"type": "string", "description": "Code type: manim_animation, simple_plot, calculation", "default": "calculation"}
                },
                "required": ["code"]
            }
        )
    ]

# ============================================================
# Handle tool execution requests
# ============================================================
@server.call_tool()
async def handle_call_tool(name: str, arguments: dict | None) -> list[TextContent | ImageContent | EmbeddedResource]:
    """Handle tool execution requests."""
    
    if name == "create_quiz":
        topic = arguments.get("topic", "")
        num_questions = arguments.get("num_questions", 3)
        return [TextContent(type="text", text=f"{topic} quiz: {num_questions} questions created")]
    
    elif name == "canvas_video":
        concept = arguments.get("concept", "")
        return [TextContent(type="text", text=f"Video for {concept}: Generated successfully")]
    
    elif name == "notepad":
        action = arguments.get("action", "")
        title = arguments.get("title", "Note")
        return [TextContent(type="text", text=f"{action}: {title} saved")]
    
    elif name == "attention_monitor":
        action = arguments.get("action", "")
        return [TextContent(type="text", text=f"Attention {action}: Complete")]
    
    elif name == "parent_notify":
        message_type = arguments.get("message_type", "")
        return [TextContent(type="text", text=f"Parent notification: {message_type} sent")]
    
    elif name == "analyzer_llm":
        analysis_type = arguments.get("analysis_type", "")
        return [TextContent(type="text", text=f"Analysis {analysis_type}: Complete")]
    
    elif name == "rag_autism_adhd":
        condition = arguments.get("condition", "general")
        return [TextContent(type="text", text=f"{condition} knowledge: Retrieved")]
    
    elif name == "python_runner":
        code_type = arguments.get("code_type", "calculation")
        return [TextContent(type="text", text=f"Python {code_type}: Executed")]
    
    else:
        raise ValueError(f"Unknown tool: {name}")

# ============================================================
# List available resources in the server
# ============================================================
@server.list_resources()
async def handle_list_resources() -> list[Resource]:
    """List educational resources"""
    return [
        Resource(
            uri="curriculum://math/elementary",
            name="Elementary Math Curriculum",
            description="Basic math concepts for K-5",
            mimeType="text/plain"
        ),
        Resource(
            uri="curriculum://science/elementary", 
            name="Elementary Science Curriculum",
            description="Science topics for young learners",
            mimeType="text/plain"
        ),
        Resource(
            uri="strategies://autism",
            name="Autism Learning Strategies",
            description="Evidence-based autism support strategies",
            mimeType="text/plain"
        ),
        Resource(
            uri="strategies://adhd",
            name="ADHD Learning Strategies", 
            description="ADHD focus and attention strategies",
            mimeType="text/plain"
        ),
        Resource(
            uri="templates://quiz",
            name="Quiz Templates",
            description="Pre-made quiz questions by topic",
            mimeType="text/plain"
        ),
        Resource(
            uri="data://progress/daily",
            name="Daily Progress Data",
            description="Today's learning activities and scores",
            mimeType="application/json"
        ),
        Resource(
            uri="data://progress/weekly", 
            name="Weekly Progress Data",
            description="This week's learning summary",
            mimeType="application/json"
        )
    ]

# ============================================================
# Handle reading PDF resources
# ============================================================
@server.read_resource()
async def handle_read_resource(uri: str):
    """Handle reading educational resources"""
    
    if uri == "curriculum://math/elementary":
        return "Elementary Math Topics: Addition, Subtraction, Multiplication, Division, Fractions, Geometry, Measurement, Time, Money"
    
    elif uri == "strategies://autism":
        return "Autism Strategies: Visual schedules, Structured routines, Clear instructions, Sensory breaks, Special interests, Small steps"

    elif uri == "data://progress/daily":
        return '{"activities": [{"subject": "math", "score": 85, "duration": 20}, {"subject": "reading", "score": 92, "duration": 15}], "total_time": 35}'
        
    elif uri == "data://progress/weekly":
        return '{"week_summary": {"total_activities": 12, "avg_score": 88, "total_time": 180, "best_subject": "reading", "needs_work": "math"}}'
        
    else:
        return f"Resource not found: {uri}"

# ============================================================
# List available prompts in the server
# ============================================================
@server.list_prompts()
async def handle_list_prompts() -> list[Prompt]:
    """List available prompts from the server"""
    return [
        Prompt(
            name="deep_analysis",
            description="Perform deep analysis on document sections",
            arguments=[
                PromptArgument(
                    name="query",
                    description="What aspect to analyze (e.g., 'main themes', 'methodology')",
                    required=True
                )
            ]
        ),
        Prompt(
            name="extract_key_information",
            description="Extract specific types of information from document sections",
            arguments=[
                PromptArgument(
                    name="info_type",
                    description="Type of information to extract (definitions, people, statistics, processes, arguments)",
                    required=True
                )
            ]
        )
    ]

# ============================================================
# Handle prompt execution requests
# ============================================================
@server.get_prompt()
async def handle_get_prompt(name: str, arguments: dict[str, str] | None) -> GetPromptResult:
    """Generate a prompt based on the requested type"""
    # Simple argument handling
    if arguments is None:
        arguments = {}
        
    if name == "deep_analysis":
        # Get query with a fallback default
        query = arguments.get("query", "main themes")
        
        return GetPromptResult(
            description=f"Deep analysis focusing on {query}",
            messages=[
                PromptMessage(
                    role="assistant", 
                    content=TextContent(
                        type="text",
                        text="I am a document analysis expert specializing in identifying key themes, arguments, and evidence in academic and technical documents."
                    )
                ),
                PromptMessage(
                    role="user", 
                    content=TextContent(
                        type="text",
                        text=f"""Please perform a deep analysis of the document section provided in the conversation, focusing on {query}.

Include in your analysis:
- Main themes and arguments presented
- Key evidence and supporting details
- Logical structure and flow of information
- Implicit assumptions made in the text
- Strengths and weaknesses of the arguments
- Connections to broader context if applicable

Format your analysis in a well-structured manner with clear headings and concise explanations.
"""
                    )
                )
            ]
        )
    
    elif name == "extract_key_information":
        # Get info_type with a fallback default
        info_type = arguments.get("info_type", "key information")
        
        return GetPromptResult(
            description=f"Extracting all mentions of {info_type} from document",
            messages=[
                PromptMessage(
                    role="assistant", 
                    content=TextContent(
                        type="text",
                        text="I am a precise information extraction specialist with expertise in technical documents."
                    )
                ),
                PromptMessage(
                    role="user", 
                    content=TextContent(
                        type="text",
                        text=f"""Based on the document section provided in the conversation, please extract all mentions of {info_type}.

Format your response as a structured list with:
1. Clear headers for each extracted element
2. Direct quotes or references when applicable
3. Brief explanations of significance where helpful
4. Page or section references if available

Be comprehensive but focus on quality over quantity. If no mention of the requested info_type is found, just return "No mentions of {info_type} found."
"""
                    )
                )
            ]
        )
    
    else:
        raise ValueError(f"Unknown prompt: {name}")


# ============================================================
# Run the MCP server using stdin/stdout streams
# ============================================================   
async def main():
    """Run the MCP server using stdin/stdout streams"""
    # Get the distribution info for versioning
    try:
        dist = metadata.distribution("document-search-mcp")
        version = dist.version
    except:
        version = "0.1.0"
    
    async with mcp.server.stdio.stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            InitializationOptions(
                server_name="document-search-mcp",
                server_version=version,
                capabilities=server.get_capabilities(
                    notification_options=NotificationOptions(),
                    experimental_capabilities={},
                ),
            ),
        )

# ============================================================
# Main Function
# ============================================================
if __name__ == "__main__":
    import asyncio
    asyncio.run(main())