from langchain.tools import tool
from langchain_openrouter import ChatOpenRouter
from langgraph.graph import StateGraph, START, END
from langchain_core.messages import HumanMessage, AIMessage, BaseMessage, SystemMessage, RemoveMessage
from langgraph.graph.message import add_messages
from typing import TypedDict, Annotated, Literal
import json


LOG_FILE = "storage/logs.jsonl"
llm = ChatOpenRouter(model = "openai/gpt-4o-mini", temperature= 0.7)

class AgentState(TypedDict):
    messages : Annotated[list[BaseMessage], add_messages]
    conversation_summary: str
    loop_counter: int



def agent_node(state: AgentState) -> AgentState:
    message = state['messages']
    summary = state.get('conversation_summary','')

    if summary:
        system_context = SystemMessage(content=f"Summary of historical conversation {summary}")
        message = [system_context] + message

    response = llm.invoke(message)
    return {"messages": [response]}


def history_log(state: AgentState):

    with open(LOG_FILE, "a", encoding="utf-8") as file:
        data = {
            "tokens_used": state['messages'][-1].usage_metadata['total_tokens'],
            "model_used": state['messages'][-1].response_metadata['model_name'],
            "model_provider": state["messages"][-1].response_metadata['model_provider']
        }
        file.write(json.dumps(data) + "\n")


def summarise_node(state: AgentState):

    old_messages = state["messages"][:-2]
    exsisting_summary = state["conversation_summary"]

    message_str = ""
    for m in old_messages:
        role = "User" if isinstance(m, HumanMessage) else "Assistance"
        message_str+=f"{role}:{m.content}"
    if exsisting_summary:
        prompt = (f"summarise the following conversation concisely:\n{message_str}"
                    f"Extend and update this summary with the following new interactions:\n{message_str}\n"  
                    f"Provide only the updated, concise running summary combining both. Dont foprget to include important details"
                    )
    else:
        prompt = f"summarise the following conversation concisely and do not forget important details:\n{message_str}"
    response = llm.invoke(prompt)

    prune = [RemoveMessage(id=m.id) for m in old_messages if m.id is not None]

    return {
        "conversation_summary": response.content,
        "messages": prune
    }



    
def summary_condition(state: AgentState) -> Literal["summarise_node", "END"]:

    if len(state['messages']) >= 8:
        return "summarise_node"
    
    return "END"




agent_builder = StateGraph(AgentState)
agent_builder.add_node('agent_node',agent_node)
agent_builder.add_node('summarise_node', summarise_node)

agent_builder.add_edge(START, 'agent_node')
agent_builder.add_conditional_edges(
    'agent_node',
    summary_condition,
    {
        "summarise_node": "summarise_node",
        "END": END
    }
)
agent_builder.add_edge('summarise_node', END)

agent = agent_builder.compile()

if __name__  == '__main__':

    current_state = {
        "messages": [],
        "conversation_summary": "",
        "loop_counter": 0
    }

    while True:

        prompt = input("[User]: ")
        user_msg = HumanMessage(content=prompt)

        if prompt == 'exit':
            break

        current_state['messages'].append(user_msg)
        
        current_state = agent.invoke(current_state)
        
        history_log(current_state)
        current_state['loop_counter']+=1

        print('[AI]: ' + current_state['messages'][-1].content + "\n" + f"message summary: {current_state['conversation_summary']}")
