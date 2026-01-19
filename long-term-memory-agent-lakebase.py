# Databricks notebook source
# MAGIC %md
# MAGIC # Mosaic AI Agent Framework: Author and deploy a Stateful Agent with Long-term memory using Databricks Lakebase as a Store
# MAGIC This notebook demonstrates how to build a stateful agent that stores and retrieves user preference using the Mosaic AI Agent Framework with Lakebase as the agent’s memory store
# MAGIC
# MAGIC In this notebook, you will:
# MAGIC 1. Author a Long-term memory Agent graph with Lakebase which stores and recalls users' preferences (via semantic search in store)
# MAGIC 2. Wrap the LangGraph agent with `ResponsesAgent` interface to ensure compatibility with Databricks features
# MAGIC 3. Test the agent's behavior locally
# MAGIC 4. Register model to Unity Catalog, log and deploy the agent for use in apps and Playground
# MAGIC
# MAGIC ## Prerequisites
# MAGIC - Have a Lakebase instance ready and running, see Databricks documentation ([AWS](https://docs.databricks.com/aws/en/oltp/create/) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/oltp/create/)). 
# MAGIC - You can create a Lakebase instance by going to SQL Warehouses -> Lakebase Postgres -> Create database instance. You will need to retrieve values from the "Connection details" section of your Lakebase to fill out this notebook.
# MAGIC - Complete all the "TODO"s throughout this notebook

# COMMAND ----------

# MAGIC %md
# MAGIC ### Install dependencies

# COMMAND ----------

# MAGIC %pip install -U -qqqq uv databricks-agents mlflow-skinny[databricks] databricks-langchain[memory]
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## First time setup only: Set up store tables for your Lakebase instance

# COMMAND ----------

from databricks.sdk import WorkspaceClient
from databricks_langchain import DatabricksStore

# TODO: Fill in your Lakebase config values
LAKEBASE_INSTANCE_NAME = "lakebase-name"

store = DatabricksStore(instance_name=LAKEBASE_INSTANCE_NAME)
store.setup()

# COMMAND ----------

# MAGIC %md
# MAGIC # Define the agent in code
# MAGIC
# MAGIC ## Write agent code to file agent.py
# MAGIC Define the agent code in a single cell below. This lets you write the agent code to a local Python file, using the `%%writefile` magic command, for subsequent logging and deployment.
# MAGIC
# MAGIC ## Wrap the LangGraph agent using the ResponsesAgent interface
# MAGIC For compatibility with Databricks AI features, the `LangGraphResponsesAgent` class implements the `ResponsesAgent` interface to wrap the LangGraph agent.
# MAGIC
# MAGIC Databricks recommends using `ResponsesAgent` as it simplifies authoring multi-turn conversational agents using an open source standard. See MLflow's [ResponsesAgent documentation](https://www.mlflow.org/docs/latest/llms/responses-agent-intro/).

# COMMAND ----------

# MAGIC %%writefile agent.py
# MAGIC import json
# MAGIC import logging
# MAGIC import os
# MAGIC from typing import Annotated, Any, Generator, Optional, Sequence, TypedDict
# MAGIC
# MAGIC import mlflow
# MAGIC from databricks_langchain import (
# MAGIC     ChatDatabricks,
# MAGIC     DatabricksStore,
# MAGIC     UCFunctionToolkit,
# MAGIC )
# MAGIC from langchain_core.messages import (
# MAGIC     AIMessage,
# MAGIC     AIMessageChunk,
# MAGIC     BaseMessage,
# MAGIC )
# MAGIC from langchain_core.runnables import RunnableConfig, RunnableLambda
# MAGIC from langchain_core.tools import tool
# MAGIC from langgraph.graph import END, StateGraph
# MAGIC from langgraph.graph.message import add_messages
# MAGIC from langgraph.prebuilt.tool_node import ToolNode
# MAGIC from mlflow.pyfunc import ResponsesAgent
# MAGIC from mlflow.types.responses import (
# MAGIC     ResponsesAgentRequest,
# MAGIC     ResponsesAgentResponse,
# MAGIC     ResponsesAgentStreamEvent,
# MAGIC     output_to_responses_items_stream,
# MAGIC     to_chat_completions_input,
# MAGIC )
# MAGIC
# MAGIC logger = logging.getLogger(__name__)
# MAGIC logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
# MAGIC
# MAGIC
# MAGIC ############################################
# MAGIC # Define your LLM endpoint and system prompt
# MAGIC ############################################
# MAGIC # TODO: Replace with your model serving endpoint
# MAGIC LLM_ENDPOINT_NAME = "databricks-claude-3-7-sonnet"
# MAGIC
# MAGIC # TODO: Update with your system prompt
# MAGIC SYSTEM_PROMPT = "You are a helpful assistant. Use the available tools to answer questions."
# MAGIC
# MAGIC # TODO: Fill in values for your lakebase instance for agent to use here
# MAGIC LAKEBASE_INSTANCE_NAME = "lakebase-name"
# MAGIC
# MAGIC # TODO: Update with your desired embedding configuration values for semantic memory search
# MAGIC # Example Model Serving endpoint for text embeddings https://docs.databricks.com/aws/en/machine-learning/foundation-model-apis/supported-models#gte-large-en
# MAGIC EMBEDDING_ENDPOINT = "databricks-gte-large-en"  
# MAGIC EMBEDDING_DIMS = 1024
# MAGIC
# MAGIC ###############################################################################
# MAGIC ## Define tools for your agent,enabling it to retrieve data or take actions
# MAGIC ## beyond text generation
# MAGIC ## To create and see usage examples of more tools, see
# MAGIC ## https://docs.databricks.com/en/generative-ai/agent-framework/agent-tool.html
# MAGIC ###############################################################################
# MAGIC
# MAGIC tools = []
# MAGIC
# MAGIC # Example UC tools; add your own as needed
# MAGIC UC_TOOL_NAMES: list[str] = []
# MAGIC if UC_TOOL_NAMES:
# MAGIC     uc_toolkit = UCFunctionToolkit(function_names=UC_TOOL_NAMES)
# MAGIC     tools.extend(uc_toolkit.tools)
# MAGIC
# MAGIC # Use Databricks vector search indexes as tools
# MAGIC # See https://docs.databricks.com/en/generative-ai/agent-framework/unstructured-retrieval-tools.html#locally-develop-vector-search-retriever-tools-with-ai-bridge
# MAGIC # List to store vector search tool instances for unstructured retrieval.
# MAGIC VECTOR_SEARCH_TOOLS = []
# MAGIC
# MAGIC # To add vector search retriever tools,
# MAGIC # use VectorSearchRetrieverTool and create_tool_info,
# MAGIC # then append the result to TOOL_INFOS.
# MAGIC # Example:
# MAGIC # VECTOR_SEARCH_TOOLS.append(
# MAGIC #     VectorSearchRetrieverTool(
# MAGIC #         index_name="",
# MAGIC #         # filters="..."
# MAGIC #     )
# MAGIC # )
# MAGIC
# MAGIC tools.extend(VECTOR_SEARCH_TOOLS)
# MAGIC
# MAGIC #####################
# MAGIC ## Define agent logic
# MAGIC #####################
# MAGIC
# MAGIC
# MAGIC class AgentState(TypedDict):
# MAGIC     messages: Annotated[Sequence[BaseMessage], add_messages]
# MAGIC     custom_inputs: Optional[dict[str, Any]]
# MAGIC     custom_outputs: Optional[dict[str, Any]]
# MAGIC     user_id: Optional[str]
# MAGIC
# MAGIC
# MAGIC class LangGraphResponsesAgent(ResponsesAgent):
# MAGIC     """Stateless agent using ResponsesAgent with user-based long-term memory.
# MAGIC
# MAGIC     Features:
# MAGIC     - Connection pooling with credential rotation via DatabricksStore
# MAGIC     - User-based long-term memory persistence (memories stored under "users".user_id) in "store" table
# MAGIC     - Tool support with UC functions
# MAGIC     - Automatic connection management - borrows connections per operation for scalability
# MAGIC     """
# MAGIC
# MAGIC     def __init__(self):
# MAGIC         self.lakebase_instance_name = LAKEBASE_INSTANCE_NAME
# MAGIC         self.system_prompt = SYSTEM_PROMPT
# MAGIC         self.model = ChatDatabricks(endpoint=LLM_ENDPOINT_NAME)
# MAGIC
# MAGIC         self._store = None
# MAGIC         self._memory_tools = None
# MAGIC
# MAGIC     @property
# MAGIC     def store(self):
# MAGIC         """Lazy initialization of DatabricksStore with semantic search support."""
# MAGIC         if self._store is None:
# MAGIC             logger.info(f"Initializing DatabricksStore with instance: {self.lakebase_instance_name} and embedding endpoint {EMBEDDING_ENDPOINT} with dims {EMBEDDING_DIMS}")
# MAGIC             self._store = DatabricksStore(
# MAGIC                 instance_name=self.lakebase_instance_name,
# MAGIC                 embedding_endpoint=EMBEDDING_ENDPOINT,
# MAGIC                 embedding_dims=EMBEDDING_DIMS,
# MAGIC             )
# MAGIC             self._store.setup()
# MAGIC         return self._store
# MAGIC
# MAGIC     @property
# MAGIC     def memory_tools(self):
# MAGIC         """Lazy initialization of memory tools."""
# MAGIC         if self._memory_tools is None:
# MAGIC             logger.info("Creating memory tools")
# MAGIC             self._memory_tools = self._create_memory_tools()
# MAGIC         return self._memory_tools
# MAGIC
# MAGIC     @property
# MAGIC     def model_with_all_tools(self):
# MAGIC         all_tools = tools + self.memory_tools
# MAGIC         return self.model.bind_tools(all_tools) if all_tools else self.model
# MAGIC
# MAGIC     def _create_memory_tools(self):
# MAGIC         """Create tools for reading and writing long-term memory."""
# MAGIC
# MAGIC         @tool
# MAGIC         def get_user_memory(query: str, config: RunnableConfig) -> str:
# MAGIC             """Search for relevant information about the user from long-term memory using semantic search via vector embeddings.
# MAGIC
# MAGIC             Use this tool to retrieve previously saved information about the user,
# MAGIC             such as their preferences, facts they've shared, or other personal details.
# MAGIC
# MAGIC             Args:
# MAGIC             """
# MAGIC             user_id = config.get("configurable", {}).get("user_id")
# MAGIC             if not user_id:
# MAGIC                 return "Memory not available - no user_id provided."
# MAGIC
# MAGIC             namespace = ("user_memories", user_id.replace(".", "-"))
# MAGIC
# MAGIC             results = self.store.search(namespace, query=query, limit=5)
# MAGIC
# MAGIC             if not results:
# MAGIC                 return "No memories found for this user."
# MAGIC
# MAGIC             memory_items = []
# MAGIC             for item in results:
# MAGIC                 memory_items.append(f"- [{item.key}]: {json.dumps(item.value)}")
# MAGIC
# MAGIC             return f"Found {len(results)} relevant memories (ranked by semantic similarity):\n" + "\n".join(memory_items)
# MAGIC
# MAGIC         @tool
# MAGIC         def save_user_memory(memory_key: str, memory_data_json: str, config: RunnableConfig) -> str:
# MAGIC             """Save information about the user to long-term memory with vector embeddings.
# MAGIC
# MAGIC             Use this tool to remember important information the user shares about themselves,
# MAGIC             such as preferences, facts, or other personal details.
# MAGIC
# MAGIC             Args:
# MAGIC                 memory_key: A descriptive key for this memory (e.g., "preferences", "favorite_color", "background_info")
# MAGIC                 memory_data_json: JSON string with the information to remember.
# MAGIC                     Example: '{"favorite_color": "purple"}'
# MAGIC             """
# MAGIC             user_id = config.get("configurable", {}).get("user_id")
# MAGIC             if not user_id:
# MAGIC                 return "Cannot save memory - no user_id provided."
# MAGIC
# MAGIC             namespace = ("user_memories", user_id.replace(".", "-"))
# MAGIC
# MAGIC             try:
# MAGIC                 memory_data = json.loads(memory_data_json)
# MAGIC                 # Validate that memory_data is a dictionary (not a list or other type)
# MAGIC                 if not isinstance(memory_data, dict):
# MAGIC                     return f"Failed to save memory: memory_data must be a JSON object (dictionary), not {type(memory_data).__name__}. Example: '{{\"key\": \"value\"}}'"
# MAGIC                 self.store.put(namespace, memory_key, memory_data)
# MAGIC                 return f"Successfully saved memory with key '{memory_key}' for user."
# MAGIC             except json.JSONDecodeError as e:
# MAGIC                 return f"Failed to save memory: Invalid JSON format - {str(e)}"
# MAGIC
# MAGIC         @tool
# MAGIC         def delete_user_memory(memory_key: str, config: RunnableConfig) -> str:
# MAGIC             """Delete a specific memory from the user's long-term memory.
# MAGIC
# MAGIC             Use this tool when the user asks you to forget something or remove
# MAGIC             a piece of information from their memory.
# MAGIC
# MAGIC             Args:
# MAGIC                 memory_key: The key of the memory to delete (e.g., "preferences", "likes", "background_info")
# MAGIC             """
# MAGIC             user_id = config.get("configurable", {}).get("user_id")
# MAGIC             if not user_id:
# MAGIC                 return "Cannot delete memory - no user_id provided."
# MAGIC
# MAGIC             namespace = ("user_memories", user_id.replace(".", "-"))
# MAGIC
# MAGIC             self.store.delete(namespace, memory_key)
# MAGIC             return f"Successfully deleted memory with key '{memory_key}' for user."
# MAGIC
# MAGIC         return [get_user_memory, save_user_memory, delete_user_memory]
# MAGIC
# MAGIC     def _create_graph(self):
# MAGIC         """Create the LangGraph workflow"""
# MAGIC         def should_continue(state: AgentState):
# MAGIC             messages = state["messages"]
# MAGIC             last_message = messages[-1]
# MAGIC             if isinstance(last_message, AIMessage) and last_message.tool_calls:
# MAGIC                 return "continue"
# MAGIC             return "end"
# MAGIC
# MAGIC         model_with_tools = self.model_with_all_tools
# MAGIC
# MAGIC         if self.system_prompt:
# MAGIC             preprocessor = RunnableLambda(
# MAGIC                 lambda state: [{"role": "system", "content": self.system_prompt}] + state["messages"]
# MAGIC             )
# MAGIC         else:
# MAGIC             preprocessor = RunnableLambda(lambda state: state["messages"])
# MAGIC
# MAGIC         model_runnable = preprocessor | model_with_tools
# MAGIC
# MAGIC         def call_model(state: AgentState, config: RunnableConfig):
# MAGIC             response = model_runnable.invoke(state, config)
# MAGIC             return {"messages": [response]}
# MAGIC
# MAGIC         workflow = StateGraph(AgentState)
# MAGIC         workflow.add_node("agent", RunnableLambda(call_model))
# MAGIC
# MAGIC         active_tools = (tools + self.memory_tools)
# MAGIC
# MAGIC         if active_tools:
# MAGIC             workflow.add_node("tools", ToolNode(active_tools))
# MAGIC             workflow.add_conditional_edges(
# MAGIC                 "agent",
# MAGIC                 should_continue,
# MAGIC                 {"continue": "tools", "end": END}
# MAGIC             )
# MAGIC             workflow.add_edge("tools", "agent")
# MAGIC         else:
# MAGIC             workflow.add_edge("agent", END)
# MAGIC
# MAGIC         workflow.set_entry_point("agent")
# MAGIC
# MAGIC         return workflow.compile()
# MAGIC
# MAGIC     def _get_user_id(self, request: ResponsesAgentRequest) -> Optional[str]:
# MAGIC         """
# MAGIC         Use user_id from chat context if available, return None if not provided
# MAGIC         """
# MAGIC         # User id from chat context as user id to store memories
# MAGIC         # https://mlflow.org/docs/latest/api_reference/python_api/mlflow.types.html#mlflow.types.agent.ChatContext
# MAGIC         if request.context and getattr(request.context, "user_id", None):
# MAGIC             return request.context.user_id
# MAGIC         return None
# MAGIC
# MAGIC     def predict(self, request: ResponsesAgentRequest) -> ResponsesAgentResponse:
# MAGIC         """Non-streaming prediction"""
# MAGIC         outputs = [
# MAGIC             event.item
# MAGIC             for event in self.predict_stream(request)
# MAGIC             if event.type == "response.output_item.done"
# MAGIC         ]
# MAGIC         return ResponsesAgentResponse(output=outputs)
# MAGIC
# MAGIC     def predict_stream(
# MAGIC         self,
# MAGIC         request: ResponsesAgentRequest,
# MAGIC     ) -> Generator[ResponsesAgentStreamEvent, None, None]:
# MAGIC         """Streaming prediction"""
# MAGIC         user_id = self._get_user_id(request)
# MAGIC
# MAGIC         # If there is no user_id, we cannot retrieve memories
# MAGIC         if not user_id:
# MAGIC             logger.error(
# MAGIC                 "Cannot store or retrieve memories without a user_id."
# MAGIC             )
# MAGIC
# MAGIC         ci = dict(request.custom_inputs or {})
# MAGIC         if user_id:
# MAGIC             ci["user_id"] = user_id
# MAGIC         request.custom_inputs = ci
# MAGIC
# MAGIC         cc_msgs = to_chat_completions_input([i.model_dump() for i in request.input])
# MAGIC
# MAGIC         run_config = {"configurable": {}}
# MAGIC         if user_id:
# MAGIC             run_config["configurable"]["user_id"] = user_id
# MAGIC
# MAGIC         graph = self._create_graph()
# MAGIC
# MAGIC         state_input = {"messages": cc_msgs}
# MAGIC         if user_id:
# MAGIC             state_input["user_id"] = user_id
# MAGIC
# MAGIC         # Stream the graph execution
# MAGIC         for event in graph.stream(
# MAGIC             state_input,
# MAGIC             run_config,
# MAGIC             stream_mode=["updates", "messages"]
# MAGIC         ):
# MAGIC             if event[0] == "updates":
# MAGIC                 for node_data in event[1].values():
# MAGIC                     if len(node_data.get("messages", [])) > 0:
# MAGIC                         yield from output_to_responses_items_stream(node_data["messages"])
# MAGIC             # Stream message chunks for real-time text generation
# MAGIC             elif event[0] == "messages":
# MAGIC                 try:
# MAGIC                     chunk = event[1][0]
# MAGIC                     if isinstance(chunk, AIMessageChunk) and (content := chunk.content):
# MAGIC                         yield ResponsesAgentStreamEvent(
# MAGIC                             **self.create_text_delta(delta=content, item_id=chunk.id),
# MAGIC                         )
# MAGIC                 except Exception as e:
# MAGIC                     logger.error(f"Error streaming chunk: {e}")
# MAGIC
# MAGIC # ----- Export model -----
# MAGIC mlflow.langchain.autolog()
# MAGIC AGENT = LangGraphResponsesAgent()
# MAGIC mlflow.models.set_model(AGENT)

# COMMAND ----------

# MAGIC %md
# MAGIC # Test the Agent locally

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

# example using user_id from ChatContext as input user_id
# https://mlflow.org/docs/latest/api_reference/python_api/mlflow.types.html#mlflow.types.agent.ChatContext
from agent import AGENT
import mlflow
from mlflow.types.responses import (
    ResponsesAgentRequest,
    ChatContext
)

req = ResponsesAgentRequest(
    input=[{"role": "user", "content": "Please remember I use Databricks and I am a python developer who likes pistachios and has a dog named Fluffy"}],
    context=ChatContext(
        conversation_id="abc",
        user_id="email@databricks.com"
    ),
)
result = AGENT.predict(req)

print(result.model_dump(exclude_none=True))

# COMMAND ----------

# Recall memory example

req = ResponsesAgentRequest(
    input=[{"role": "user", "content": "What data platform do I use?"}],
    context=ChatContext(
        conversation_id="abc",
        user_id="email@databricks.com"
    ),
)
result = AGENT.predict(req)

print(result.model_dump(exclude_none=True))

# COMMAND ----------

# MAGIC %md
# MAGIC # Log the agent as an MLflow model
# MAGIC Log the agent as code from the agent.py file. See [MLflow - Models from Code](https://mlflow.org/docs/latest/models.html#models-from-code).
# MAGIC
# MAGIC ## Enable automatic authentication for Databricks resources
# MAGIC For the most common Databricks resource types, Databricks supports and recommends declaring resource dependencies for the agent upfront during logging. This enables automatic authentication passthrough when you deploy the agent. With automatic authentication passthrough, Databricks automatically provisions, rotates, and manages short-lived credentials to securely access these resource dependencies from within the agent endpoint.
# MAGIC
# MAGIC To enable automatic authentication, specify the dependent Databricks resources when calling `mlflow.pyfunc.log_model()`.
# MAGIC
# MAGIC **TODO:** 
# MAGIC - Add lakebase as a resource type
# MAGIC - If your Unity Catalog tool queries a [vector search index](https://docs.databricks.com/docs%20link) or leverages [external functions](https://docs.databricks.com/docs%20link), you need to include the dependent vector search index and UC connection objects, respectively, as resources. See docs ([AWS](https://docs.databricks.com/generative-ai/agent-framework/log-agent.html#specify-resources-for-automatic-authentication-passthrough) | [Azure](https://learn.microsoft.com/azure/databricks/generative-ai/agent-framework/log-agent#resources)).

# COMMAND ----------

# Determine Databricks resources to specify for automatic auth passthrough at deployment time
import mlflow
from agent import tools, LLM_ENDPOINT_NAME, LAKEBASE_INSTANCE_NAME
from databricks_langchain import VectorSearchRetrieverTool
from mlflow.models.resources import DatabricksFunction, DatabricksServingEndpoint, DatabricksLakebase
from unitycatalog.ai.langchain.toolkit import UnityCatalogTool
from pkg_resources import get_distribution

resources = [DatabricksServingEndpoint(LLM_ENDPOINT_NAME), DatabricksLakebase(database_instance_name=LAKEBASE_INSTANCE_NAME)]

for tool in tools:
    if isinstance(tool, VectorSearchRetrieverTool):
        resources.extend(tool.resources)
    elif isinstance(tool, UnityCatalogTool):
        resources.append(DatabricksFunction(function_name=tool.uc_function_name))

input_example = {
    "input": [
        {
            "role": "user",
            "content": "What is an LLM agent?"
        }
    ],
}

logged_agent_info = mlflow.pyfunc.log_model(
    name="agent",
    python_model="agent.py",
    input_example=input_example,
    resources=resources,
    pip_requirements=[
        "mlflow==3.6.0",
        f"databricks-langchain[memory]=={get_distribution('databricks-langchain[memory]').version}",
    ]
)

# COMMAND ----------

# MAGIC %md
# MAGIC # Evaluate the agent with Agent Evaluation
# MAGIC Use Mosaic AI Agent Evaluation to evalaute the agent's responses based on expected responses and other evaluation criteria. Use the evaluation criteria you specify to guide iterations, using MLflow to track the computed quality metrics. See Databricks documentation ([AWS](https://docs.databricks.com/(https://docs.databricks.com/aws/generative-ai/agent-evaluation) | [Azure](https://learn.microsoft.com/azure/databricks/generative-ai/agent-evaluation/)).
# MAGIC
# MAGIC To evaluate your tool calls, add custom metrics. See Databricks documentation ([AWS](https://docs.databricks.com/en/generative-ai/agent-evaluation/custom-metrics.html#evaluating-tool-calls) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-evaluation/custom-metrics#evaluating-tool-calls)).

# COMMAND ----------

import mlflow
from mlflow.genai.scorers import RelevanceToQuery, RetrievalGroundedness, RetrievalRelevance, Safety

eval_dataset = [
    {
        "inputs": {"input": [{"role": "user", "content": "Calculate the 15th Fibonacci number"}]},
        "expected_response": "The 15th Fibonacci number is 610.",
    }
]

eval_results = mlflow.genai.evaluate(
    data=eval_dataset,
    predict_fn=lambda input: AGENT.predict({"input": input}),
    scorers=[RelevanceToQuery(), Safety()],  # add more scorers here if they're applicable
)

# Review the evaluation results in the MLfLow UI (see console output)

# COMMAND ----------

# MAGIC %md
# MAGIC # Pre-deployment agent validation
# MAGIC Before registering and deploying the agent, perform pre-deployment checks using the mlflow.models.predict() API.

# COMMAND ----------

mlflow.models.predict(
    model_uri=logged_agent_info.model_uri,
    input_data={"input": [{"role": "user", "content": "I am working on stateful agents"}]},
    env_manager="uv",
)

# COMMAND ----------

# MAGIC %md
# MAGIC # Register the model to Unity Catalog
# MAGIC Update the `catalog`, `schema`, and `model_name` below to register the MLflow model to Unity Catalog.

# COMMAND ----------

mlflow.set_registry_uri("databricks-uc")

# TODO: define the catalog, schema, and model name for your UC model
catalog = "catalog"
schema = "schema"
model_name = "long-term-memory-agent"

UC_MODEL_NAME = f"{catalog}.{schema}.{model_name}"

# register the model to UC
uc_registered_model_info = mlflow.register_model(
    model_uri=logged_agent_info.model_uri, name=UC_MODEL_NAME
)

# COMMAND ----------

# MAGIC %md
# MAGIC Deploy the agent

# COMMAND ----------

from databricks import agents
agents.deploy(UC_MODEL_NAME, uc_registered_model_info.version, tags = {"endpointSource": "docs"})

# COMMAND ----------

# MAGIC %md
# MAGIC # Next steps
# MAGIC It will take around 15 minutes for you to finish deploying your agent. After your agent is deployed, you can chat with it in AI playground to perform additional checks, share it with SMEs in your organization for feedback, or embed it in a production application. 
# MAGIC
# MAGIC Now, with your stateful agent, you can pick up past threads and continue the conversation.
# MAGIC
# MAGIC You can query your Lakebase instance to see a record of your user memories. Here is a basic query to see items in the store:
# MAGIC ```
# MAGIC select *
# MAGIC from public.store
# MAGIC order by updated_at desc
# MAGIC limit 50;
# MAGIC ```