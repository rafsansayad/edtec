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
            name="explain_concept",
            description="Explain any concept in simple, child-friendly terms",
            inputSchema={
                "type": "object",
                "properties": {
                    "concept": {
                        "type": "string",
                        "description": "The concept to explain"
                    },
                    "age_level": {
                        "type": "string",
                        "description": "Age level (elementary, middle, high)",
                        "default": "elementary"
                    }
                },
                "required": ["concept"]
            }
        ),
        Tool(
            name="create_quiz",
            description="Create a fun quiz about any topic",
            inputSchema={
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "The topic for the quiz"
                    },
                    "num_questions": {
                        "type": "integer",
                        "description": "Number of questions (1-5)",
                        "default": 3
                    }
                },
                "required": ["topic"]
            }
        ),
        Tool(
            name="fun_fact",
            description="Share an interesting fun fact about any topic",
            inputSchema={
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "The topic to get a fun fact about"
                    }
                },
                "required": ["topic"]
            }
        ),
        Tool(
            name="learning_encouragement",
            description="Provide motivational and encouraging messages for learning",
            inputSchema={
                "type": "object",
                "properties": {
                    "situation": {
                        "type": "string",
                        "description": "Learning situation (struggling, success, starting_new, taking_break)"
                    }
                },
                "required": ["situation"]
            }
        ),
        Tool(
            name="suggest_activity",
            description="Suggest a fun educational activity",
            inputSchema={
                "type": "object",
                "properties": {
                    "subject": {
                        "type": "string",
                        "description": "Subject area (math, science, reading, art, etc.)"
                    },
                    "time_available": {
                        "type": "string",
                        "description": "Available time (5min, 15min, 30min, 1hour)"
                    }
                },
                "required": ["subject"]
            }
        ),
        # ============================================================
        # NEW EDUCATIONAL TOOLS
        # ============================================================
        Tool(
            name="canvas_video",
            description="Generate educational videos and animations",
            inputSchema={
                "type": "object",
                "properties": {
                    "concept": {
                        "type": "string",
                        "description": "The concept to visualize"
                    },
                    "video_type": {
                        "type": "string",
                        "description": "Type of video (animation, diagram, story)",
                        "default": "animation"
                    },
                    "duration": {
                        "type": "integer",
                        "description": "Video duration in seconds",
                        "default": 30
                    }
                },
                "required": ["concept"]
            }
        ),
        Tool(
            name="notepad",
            description="Write notes, create checklists and make learning plans",
            inputSchema={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "Action to perform (write_note, create_checklist, make_plan)"
                    },
                    "content": {
                        "type": "string",
                        "description": "Content for the note, checklist items, or plan details"
                    },
                    "title": {
                        "type": "string",
                        "description": "Title for the note/checklist/plan"
                    }
                },
                "required": ["action", "content"]
            }
        ),
        Tool(
            name="attention_monitor",
            description="Monitor student attention and engagement levels",
            inputSchema={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "Action to perform (start_monitoring, check_attention, get_report)"
                    },
                    "duration": {
                        "type": "integer",
                        "description": "Monitoring duration in minutes",
                        "default": 10
                    }
                },
                "required": ["action"]
            }
        ),
        Tool(
            name="parent_notify",
            description="Send notifications and updates to parents",
            inputSchema={
                "type": "object",
                "properties": {
                    "message_type": {
                        "type": "string",
                        "description": "Type of message (progress_update, alert, achievement)"
                    },
                    "message": {
                        "type": "string",
                        "description": "Message content to send"
                    },
                    "urgency": {
                        "type": "string",
                        "description": "Message urgency (low, medium, high)",
                        "default": "low"
                    }
                },
                "required": ["message_type", "message"]
            }
        ),
        Tool(
            name="progress_tracker",
            description="Track and record learning progress",
            inputSchema={
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "Action to perform (log_activity, view_progress, generate_report)"
                    },
                    "activity": {
                        "type": "string",
                        "description": "Learning activity completed"
                    },
                    "score": {
                        "type": "integer",
                        "description": "Performance score (0-100)"
                    },
                    "duration": {
                        "type": "integer",
                        "description": "Activity duration in minutes"
                    }
                },
                "required": ["action"]
            }
        ),
        Tool(
            name="analyzer_llm",
            description="Analyze learning patterns and suggest interventions",
            inputSchema={
                "type": "object",
                "properties": {
                    "analysis_type": {
                        "type": "string",
                        "description": "Type of analysis (learning_pattern, intervention_needed, long_term_plan)"
                    },
                    "data_timeframe": {
                        "type": "string",
                        "description": "Timeframe for analysis (daily, weekly, monthly)",
                        "default": "weekly"
                    }
                },
                "required": ["analysis_type"]
            }
        ),
        Tool(
            name="rag_autism_adhd",
            description="Access specialized knowledge about autism, ADHD, and learning differences",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Question about learning strategies, autism, or ADHD"
                    },
                    "condition": {
                        "type": "string",
                        "description": "Specific condition (autism, adhd, general)",
                        "default": "general"
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="python_runner",
            description="Execute Python code and create mathematical visualizations with Manim",
            inputSchema={
                "type": "object",
                "properties": {
                    "code": {
                        "type": "string",
                        "description": "Python code to execute (especially Manim animations)"
                    },
                    "code_type": {
                        "type": "string",
                        "description": "Type of code (manim_animation, simple_plot, calculation)",
                        "default": "calculation"
                    }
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
    
    if name == "explain_concept":
        concept = arguments.get("concept", "")
        age_level = arguments.get("age_level", "elementary")
        
        explanations = {
            "gravity": {
                "elementary": "Gravity is like an invisible force that pulls things down! It's why when you drop a ball, it falls to the ground instead of floating away. The Earth is really big and heavy, so it pulls everything toward it!",
                "middle": "Gravity is a force that attracts objects with mass toward each other. The more massive an object is, the stronger its gravitational pull. Earth's gravity keeps us on the ground and the moon orbiting around us!",
                "high": "Gravity is a fundamental force described by Einstein's theory of general relativity. It's the curvature of spacetime caused by mass and energy, affecting how objects move through space."
            },
            "photosynthesis": {
                "elementary": "Photosynthesis is how plants make their own food! They use sunlight, water, and air to create sugar that helps them grow. It's like plants are little chefs cooking with sunshine!",
                "middle": "Photosynthesis is the process where plants convert sunlight, carbon dioxide, and water into glucose (sugar) and oxygen. The chlorophyll in leaves captures light energy to power this amazing chemical reaction.",
                "high": "Photosynthesis involves light-dependent reactions in the thylakoids and the Calvin cycle in the stroma, converting light energy into chemical energy stored in glucose molecules."
            }
        }
        
        if concept.lower() in explanations:
            explanation = explanations[concept.lower()].get(age_level, explanations[concept.lower()]["elementary"])
        else:
            explanation = f"Great question about {concept}! While I don't have a specific explanation ready, {concept} is a fascinating topic to explore. Would you like to learn more together?"
        
        return [TextContent(type="text", text=f"🌟 Let me explain {concept}!\n\n{explanation}")]
    
    elif name == "create_quiz":
        topic = arguments.get("topic", "")
        num_questions = min(arguments.get("num_questions", 3), 5)
        
        quiz_templates = {
            "animals": [
                "🐘 Which animal is known as the largest land mammal?",
                "🦒 What animal has the longest neck?", 
                "🐧 Which bird cannot fly but is an excellent swimmer?",
                "🦘 Which animal carries its babies in a pouch?",
                "🐺 What do we call a group of wolves?"
            ],
            "space": [
                "🌙 How many phases does the moon have?",
                "☀️ What is the closest star to Earth?",
                "🪐 Which planet has beautiful rings around it?",
                "🚀 What do astronauts wear to breathe in space?",
                "⭐ What do we call a group of stars that form a pattern?"
            ],
            "math": [
                "➕ What is 7 + 8?",
                "🔢 What comes after 99?",
                "📐 How many sides does a triangle have?",
                "🟦 What shape has 4 equal sides?",
                "⏰ How many minutes are in an hour?"
            ]
        }
        
        questions = quiz_templates.get(topic.lower(), [
            f"🤔 What's your favorite thing about {topic}?",
            f"📚 Can you name something related to {topic}?",
            f"🌟 What would you like to learn about {topic}?"
        ])
        
        selected_questions = questions[:num_questions]
        quiz_text = f"🎯 Fun Quiz About {topic.title()}!\n\n"
        for i, question in enumerate(selected_questions, 1):
            quiz_text += f"{i}. {question}\n"
        
        quiz_text += "\n💫 Take your time thinking about each question!"
        
        return [TextContent(type="text", text=quiz_text)]
    
    elif name == "fun_fact":
        topic = arguments.get("topic", "")
        
        facts = {
            "ocean": "🌊 Did you know that we've only explored about 5% of our oceans? There are amazing creatures and places down there we haven't even discovered yet!",
            "space": "🌌 A day on Venus is longer than its year! It takes Venus longer to spin once than to go around the Sun!",
            "animals": "🐙 Octopuses have three hearts and blue blood! Two hearts pump blood to their gills, and one pumps blood to the rest of their body.",
            "plants": "🌱 Some trees can 'talk' to each other through their roots! They share nutrients and warn each other about dangers.",
            "human body": "🧠 Your brain uses about 20% of your body's energy, even though it's only 2% of your body weight!",
            "dinosaurs": "🦕 Some dinosaurs were no bigger than chickens, while others were as long as three school buses!",
            "weather": "⚡ Lightning is 5 times hotter than the surface of the Sun!",
            "rainbow": "🌈 You can never actually reach the end of a rainbow - it moves as you move!"
        }
        
        fact = facts.get(topic.lower(), f"🤔 {topic.title()} is such an interesting topic! There are so many amazing things to discover about it. What would you like to know?")
        
        return [TextContent(type="text", text=f"✨ Fun Fact Time!\n\n{fact}")]
    
    elif name == "learning_encouragement":
        situation = arguments.get("situation", "")
        
        encouragements = {
            "struggling": "🌟 Hey, it's totally okay to find things challenging! Every expert was once a beginner. You're learning and growing, and that's what matters most. Take a deep breath - you've got this! 💪",
            "success": "🎉 Wow! Look at you succeeding! I'm so proud of how hard you've been working. Your effort is really paying off! Keep up the amazing work! ⭐",
            "starting_new": "🚀 How exciting that you're starting something new! New adventures in learning are the best. Remember, everyone starts somewhere, and you're being so brave by trying! 🌈",
            "taking_break": "😌 Taking breaks is super important for your brain! You've been working hard, and now it's time to rest and recharge. When you come back, you'll be even more ready to learn! 🧘"
        }
        
        message = encouragements.get(situation, "🌟 Remember, every step you take in learning is a step toward becoming even more amazing! I believe in you! ✨")
        
        return [TextContent(type="text", text=message)]
    
    elif name == "suggest_activity":
        subject = arguments.get("subject", "")
        time_available = arguments.get("time_available", "15min")
        
        activities = {
            "math": {
                "5min": "🔢 Count by 2s, 5s, or 10s as high as you can!",
                "15min": "📊 Create a graph of your favorite colors by asking family members!",
                "30min": "🎲 Play a dice game - roll two dice and practice adding the numbers!",
                "1hour": "🏪 Set up a pretend store and practice making change with real coins!"
            },
            "science": {
                "5min": "🔍 Look around and find 5 things made of different materials!",
                "15min": "🌱 Start growing beans in a jar with wet paper towels!",
                "30min": "🌈 Make a rainbow with a glass of water and sunlight!",
                "1hour": "🔬 Create a simple volcano with baking soda and vinegar!"
            },
            "reading": {
                "5min": "📖 Read aloud to a pet, stuffed animal, or family member!",
                "15min": "✍️ Write a short story about your day!",
                "30min": "🎭 Act out your favorite book with family!",
                "1hour": "📚 Start a reading fort with blankets and pillows!"
            },
            "art": {
                "5min": "🎨 Draw your mood using only colors and shapes!",
                "15min": "✂️ Make a collage from old magazines!",
                "30min": "🖼️ Create art using things from nature!",
                "1hour": "🎪 Design and build something amazing with recycled materials!"
            }
        }
        
        activity = activities.get(subject.lower(), {}).get(time_available, f"🎯 Spend some time exploring {subject} in a way that makes you curious and excited!")
        
        return [TextContent(type="text", text=f"🎉 Perfect {subject} activity for {time_available}!\n\n{activity}\n\n✨ Have fun learning!")]
    
    # ============================================================
    # NEW EDUCATIONAL TOOLS IMPLEMENTATIONS
    # ============================================================
    
    elif name == "canvas_video":
        concept = arguments.get("concept", "")
        video_type = arguments.get("video_type", "animation")
        duration = arguments.get("duration", 30)
        
        # Mock video generation
        video_mock = f"""🎬 Generated {video_type} for '{concept}' ({duration}s)
        
📹 Video Preview:
┌─────────────────────────────────┐
│  🎭 ANIMATED EXPLANATION OF:    │
│     {concept.upper()}           │
│                                │
│  📊 Visual elements included:   │
│  • Interactive diagrams        │
│  • Step-by-step animations     │
│  • Colorful illustrations      │
│                                │
│  ⏱️ Duration: {duration} seconds │
└─────────────────────────────────┘

🎯 Video ready for playback!
📍 Path: /videos/{concept.replace(' ', '_')}.mp4"""
        
        return [TextContent(type="text", text=video_mock)]
    
    elif name == "notepad":
        action = arguments.get("action", "")
        content = arguments.get("content", "")
        title = arguments.get("title", "My Note")
        
        if action == "write_note":
            note_output = f"""📝 Note Saved: {title}
            
📄 Content:
{content}

✅ Saved to: /notes/{title.replace(' ', '_')}.txt
🕒 Created: {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M')}"""
        
        elif action == "create_checklist":
            items = content.split(',') if ',' in content else [content]
            checklist = f"📋 Checklist: {title}\n\n"
            for i, item in enumerate(items, 1):
                checklist += f"☐ {i}. {item.strip()}\n"
            checklist += f"\n✅ Checklist saved with {len(items)} items!"
            note_output = checklist
        
        elif action == "make_plan":
            plan_output = f"""📅 Learning Plan: {title}
            
🎯 Plan Details:
{content}

📊 Plan Structure:
• Goal setting ✓
• Timeline creation ✓
• Progress milestones ✓
• Success metrics ✓

💾 Plan saved for future reference!"""
            note_output = plan_output
        else:
            note_output = f"❓ Unknown action: {action}. Try: write_note, create_checklist, or make_plan"
        
        return [TextContent(type="text", text=note_output)]
    
    elif name == "attention_monitor":
        action = arguments.get("action", "")
        duration = arguments.get("duration", 10)
        
        if action == "start_monitoring":
            monitor_output = f"""👁️ Attention Monitoring Started
            
🎯 Monitoring Settings:
• Duration: {duration} minutes
• Face detection: ON
• Eye tracking: ON
• Distraction alerts: ON

📊 Real-time Status:
👀 Eyes on screen: 85%
🧠 Attention level: HIGH
⚡ Engagement score: 8.5/10

🔔 Will alert if attention drops below 60%"""
        
        elif action == "check_attention":
            attention_score = 82  # Mock score
            monitor_output = f"""📈 Current Attention Status
            
👁️ Attention Score: {attention_score}%
📊 Status: {"🟢 FOCUSED" if attention_score > 70 else "🟡 MODERATE" if attention_score > 50 else "🔴 DISTRACTED"}

📋 Details:
• Eye contact with screen: 85%
• Head position: Stable
• Movement level: Low
• Time focused: 7 min 23 sec

💡 Recommendation: {"Keep up the great focus!" if attention_score > 70 else "Take a short break and stretch!"}"""
        
        elif action == "get_report":
            monitor_output = f"""📊 Attention Report (Last {duration} minutes)
            
📈 Summary:
• Average attention: 78%
• Peak focus time: 4 min 15 sec
• Distraction events: 2
• Overall rating: 8.2/10

🎯 Focus Periods:
• 09:15-09:18 ████████████ 92%
• 09:20-09:24 ██████████░░ 76%
• 09:25-09:28 ████████░░░░ 65%

💡 Insights: Best focus during visual activities!"""
        else:
            monitor_output = f"❓ Unknown action: {action}. Try: start_monitoring, check_attention, or get_report"
        
        return [TextContent(type="text", text=monitor_output)]
    
    elif name == "parent_notify":
        message_type = arguments.get("message_type", "")
        message = arguments.get("message", "")
        urgency = arguments.get("urgency", "low")
        
        urgency_icons = {"low": "💙", "medium": "🧡", "high": "❤️"}
        priority = urgency_icons.get(urgency, "💙")
        
        notification_output = f"""📱 Parent Notification Sent
        
{priority} Message Type: {message_type.upper()}
📝 Content: {message}
⚡ Priority: {urgency.upper()}

📨 Delivery Status:
• SMS: ✅ Delivered
• Email: ✅ Delivered  
• App push: ✅ Delivered

👨‍👩‍👧‍👦 Sent to: Parents/Guardians
🕒 Time: {__import__('datetime').datetime.now().strftime('%H:%M')}

💬 Auto-reply available for parents to respond"""
        
        return [TextContent(type="text", text=notification_output)]
    
    elif name == "progress_tracker":
        action = arguments.get("action", "")
        activity = arguments.get("activity", "")
        score = arguments.get("score", 0)
        duration = arguments.get("duration", 0)
        
        if action == "log_activity":
            progress_output = f"""📊 Activity Logged Successfully
            
🎯 Activity: {activity}
⭐ Score: {score}/100
⏱️ Duration: {duration} minutes
📅 Date: {__import__('datetime').datetime.now().strftime('%Y-%m-%d')}

📈 Performance Trend:
{"🔥 Improving!" if score > 75 else "📚 Keep practicing!" if score > 50 else "💪 You've got this!"}

🏆 Achievements:
{"🎉 High Score!" if score > 85 else "✨ Good Progress!" if score > 70 else "🌟 Effort Counts!"}"""
        
        elif action == "view_progress":
            progress_output = f"""📈 Learning Progress Overview
            
📊 Recent Activities:
• Math Practice: 85% ⭐⭐⭐⭐
• Reading Exercise: 78% ⭐⭐⭐
• Science Quiz: 92% ⭐⭐⭐⭐⭐

🎯 This Week:
• Total time: 4h 32min
• Activities completed: 12
• Average score: 81%
• Improvement: +15%

🏆 Achievements Unlocked:
• 🔥 Daily Streak: 5 days
• 📚 Reading Master: Level 3
• 🧮 Math Wizard: Level 2"""
        
        elif action == "generate_report":
            progress_output = f"""📋 Progress Report
            
👤 Student Performance Summary
📅 Period: Last 30 days

📊 Key Metrics:
• Total learning time: 18h 45min
• Sessions completed: 47
• Average engagement: 84%
• Goal completion: 89%

📈 Subject Performance:
• Mathematics: 85% (↗️ +12%)
• Science: 79% (↗️ +8%)  
• Reading: 91% (↗️ +5%)
• Art: 88% (↗️ +15%)

🎯 Recommendations:
• Continue strength in reading
• Focus practice on science concepts
• Maintain daily routine"""
        else:
            progress_output = f"❓ Unknown action: {action}. Try: log_activity, view_progress, or generate_report"
        
        return [TextContent(type="text", text=progress_output)]
    
    elif name == "analyzer_llm":
        analysis_type = arguments.get("analysis_type", "")
        timeframe = arguments.get("data_timeframe", "weekly")
        
        if analysis_type == "learning_pattern":
            analysis_output = f"""🧠 Learning Pattern Analysis ({timeframe})
            
📊 Identified Patterns:
• Peak learning time: 10:00-11:30 AM
• Best subject: Visual arts (92% avg)
• Preferred duration: 15-20 minute sessions
• Learning style: Visual + Kinesthetic

🎯 Strengths:
• Excellent visual processing
• Strong creative thinking
• Good attention to detail
• Responds well to interactive content

⚠️ Areas for support:
• Needs breaks every 20 minutes
• Benefits from movement-based learning
• Requires clear visual instructions

💡 Recommendations:
• Use more visual aids
• Include hands-on activities
• Schedule frequent short breaks"""
        
        elif analysis_type == "intervention_needed":
            analysis_output = f"""🚨 Intervention Analysis
            
📈 Current Status: MONITORING
🎯 Attention score trend: Declining (-12%)
⏰ Session completion: 67% (target: 80%)

🔍 Identified Issues:
• Increased distraction after 15 min
• Lower scores in text-heavy activities
• Difficulty with sequential instructions

💡 Suggested Interventions:
1. 🎯 Reduce session length to 12-15 min
2. 🎨 Add more visual/interactive elements  
3. 🧩 Break complex tasks into smaller steps
4. ⏰ Schedule movement breaks

🚀 Expected Impact:
• +20% attention retention
• +15% task completion
• Improved engagement scores"""
        
        elif analysis_type == "long_term_plan":
            analysis_output = f"""📅 Long-term Learning Plan (Next 3 months)
            
🎯 Primary Goals:
• Increase sustained attention to 25 minutes
• Improve math fluency by 30%
• Develop self-regulation skills

📊 Monthly Milestones:
Month 1: Foundation Building
• Establish routine ✓
• Baseline assessments ✓
• Tool familiarization ✓

Month 2: Skill Development  
• Attention training
• Adaptive learning paths
• Progress tracking

Month 3: Integration & Mastery
• Independent learning
• Peer collaboration
• Performance evaluation

🔧 Support Strategies:
• Sensory-friendly environment
• Multi-modal content delivery
• Regular parent communication
• Celebration of small wins"""
        else:
            analysis_output = f"❓ Unknown analysis type: {analysis_type}. Try: learning_pattern, intervention_needed, or long_term_plan"
        
        return [TextContent(type="text", text=analysis_output)]
    
    elif name == "rag_autism_adhd":
        query = arguments.get("query", "")
        condition = arguments.get("condition", "general")
        
        # Mock knowledge base responses
        knowledge_responses = {
            "autism": {
                "learning strategies": """🧩 Autism Learning Strategies:
                
✨ Evidence-based approaches:
• Visual schedules and supports
• Structured, predictable routines
• Special interests as learning motivators
• Sensory-friendly environments
• Clear, concrete instructions

🎯 Effective techniques:
• Break tasks into small steps
• Use visual cues and supports
• Provide processing time
• Minimize sensory overload
• Celebrate small achievements

📚 Research shows: Children with autism benefit from individualized, visual, and structured learning approaches."""
            },
            "adhd": {
                "focus techniques": """⚡ ADHD Focus Techniques:
                
🎯 Proven strategies:
• Movement breaks every 15-20 minutes
• Fidget tools for self-regulation
• Clear, immediate feedback
• Gamification of learning tasks
• Time-based goals and rewards

💡 Environmental supports:
• Minimize distractions
• Consistent routines
• Visual reminders
• Organized workspace
• Background music (if helpful)

📊 Research indicates: Multi-sensory, interactive learning with frequent breaks maximizes attention."""
            }
        }
        
        default_response = f"""📚 Knowledge Base Response
        
🔍 Query: "{query}"
🏷️ Condition: {condition}

💡 General Learning Support Strategies:
• Individualized learning pace
• Multi-sensory approaches  
• Positive reinforcement
• Clear expectations
• Regular breaks
• Celebrating progress

📖 For specific strategies, try queries like:
• "learning strategies"
• "focus techniques" 
• "sensory supports"
• "communication methods"

🔬 All recommendations based on current research and best practices."""
        
        # Simple keyword matching for mock responses
        if condition == "autism" and "learning" in query.lower():
            response = knowledge_responses["autism"]["learning strategies"]
        elif condition == "adhd" and "focus" in query.lower():
            response = knowledge_responses["adhd"]["focus techniques"]
        else:
            response = default_response
        
        return [TextContent(type="text", text=response)]
    
    elif name == "python_runner":
        code = arguments.get("code", "")
        code_type = arguments.get("code_type", "calculation")
        
        if code_type == "manim_animation":
            manim_output = f"""🎬 Manim Animation Generated
            
🖥️ Code executed:
```python
{code[:200]}{"..." if len(code) > 200 else ""}
```

📊 Animation Details:
• Scene: Mathematical visualization
• Duration: 10 seconds
• Resolution: 1080p
• Format: MP4

🎯 Generated Files:
• animation.mp4 ✅
• scene_thumbnail.png ✅

📱 Preview:
┌─────────────────────────────┐
│    🎭 MANIM ANIMATION       │
│                            │
│   📈 [Mathematical Graph]   │
│   🔄 [Smooth Transitions]   │
│   ✨ [Visual Effects]       │
│                            │
│   ▶️ Ready to play!        │
└─────────────────────────────┘"""
        
        elif code_type == "simple_plot":
            plot_output = f"""📊 Plot Generated
            
🖥️ Python Code:
```python
{code[:150]}{"..." if len(code) > 150 else ""}
```

📈 Plot created successfully!
• Type: Interactive visualization
• Data points: Rendered
• Axes: Labeled
• Colors: Applied

💾 Saved as: plot_output.png"""
        
        else:  # calculation
            # Mock execution result
            calc_output = f"""🧮 Code Execution Result
            
🖥️ Code:
```python
{code}
```

✅ Execution Status: SUCCESS
⚡ Runtime: 0.23 seconds

📊 Output:
> Calculation completed
> Result ready for display

💡 All code executed in safe environment"""
        
        return [TextContent(type="text", text=manim_output if code_type == "manim_animation" else plot_output if code_type == "simple_plot" else calc_output)]
    
    else:
        raise ValueError(f"Unknown tool: {name}")

# ============================================================
# List available resources in the server
# ============================================================
@server.list_resources()
async def handle_list_resources() -> list[Resource]:
    """List all available document resources"""
    resources = []

    # Find all available PDFs in testing directory
    try:
        pdf_files = glob.glob("./testing/*.pdf")
        for pdf_path in pdf_files:
            filename = os.path.basename(pdf_path)
            name_without_ext = os.path.splitext(filename)[0]
            
            resources.append(
                Resource(
                    uri=f"document://pdf/{name_without_ext}",
                    name=name_without_ext.replace('_', ' ').title(),
                    description=f"PDF Document: {name_without_ext}",
                    mimeType="application/pdf"
                )
            )
    except Exception as e:
        logger.error(f"Error scanning for PDF files: {e}")
    
    return resources

# ============================================================
# Handle reading PDF resources
# ============================================================
@server.read_resource()
async def handle_read_resource(uri: str):
    """Handle reading PDF resources"""
    
    if not str(uri).startswith("document://"):
        raise ValueError(f"Unsupported URI scheme: {uri}")
    
    path_parts = str(uri).split("/")
    if len(path_parts) < 4:
        raise ValueError(f"Invalid URI format: {uri}")
    
    resource_type = path_parts[2]
    if resource_type != "pdf":
        raise ValueError(f"Unsupported resource type: {resource_type}")
        
    document_name = path_parts[3]
    
    try:            
        # Construct path - assuming documents are in ./testing/
        path = f"./testing/{document_name}"
        if not path.endswith('.pdf'):
            path += '.pdf'
            
        # Load the document
        loader = PyPDFLoader(path)
        pages = loader.load()
        
        # Combine all pages into one text with page markers
        full_text = ""
        for i, page in enumerate(pages):
            full_text += f"\n\n--- Page {i+1} ---\n\n"
            full_text += page.page_content
        logger.info(f"Loaded document {document_name} with {len(pages)} pages. Preview: {full_text[:200]}...")
        return full_text
    except Exception as e:
        error_message = f"Error loading document: {str(e)}"
        logger.error(error_message)
        return error_message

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