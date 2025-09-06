# Simple MCP Examples

## Technical Overview
The architecture consists of a server-client model where the server handles tool execution and the client manages user interactions.

## Tool Calling Implementation
Tool calling is managed through the MCP (Modular Communication Protocol) framework. The server defines various tools that can be executed based on user input or system triggers. These tools are listed and called using decorators like `@server.list_tools()` and `@server.call_tool()`. The interaction between the server and client is facilitated by asynchronous communication, allowing for real-time tool execution and response handling.

## ChromaDB Integration
ChromaDB is utilized to manage and query educational documents. It stores document embeddings generated using OpenAI's embedding functions, allowing for efficient search and retrieval. The server initializes a ChromaDB client and connects to a collection named `pdf_collection`, which is used to store and query document data. This integration supports personalized learning by providing relevant document content based on user queries.

## LLM Usage
The project integrates a language model (LLM) to enhance interaction and content generation. The LLM is accessed via the OpenAI API, using the `gpt-4o` model for generating responses and processing queries. The client sends user inputs to the LLM, which then provides contextually relevant responses. This integration allows Lumina to offer conversational support, generate educational content, and adapt to the user's learning needs in real-time.


## Usage Details
To interact with Lumina, follow these steps:

- **Start the Server**: Ensure the server is running by executing `python server.py`.
- **Run the Client**: Use `python client.py` to start the client interface.
- **Interact with Lumina**: Type messages to interact with Lumina. Use 'q' to quit the session.


