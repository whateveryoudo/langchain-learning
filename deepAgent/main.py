from dotenv import load_dotenv
from langchain_community.chat_models import ChatTongyi
from langchain.messages import HumanMessage
from deepagents import create_deep_agent
from dashscope import Generation
from data_analysis_agent import backend
from langgraph.checkpoint.memory import InMemorySaver
import base64
import os
import uuid

load_dotenv()
chat = ChatTongyi(api_key=os.getenv("VOLC_ACCESSKEY"), model_name="qwen-max")


def web_search(query: str) -> str:
    """网页搜索

    Args:
        query (str): 搜索关键词
    Returns:
        str: 搜索结果
    """
    try:
        resp = Generation.call(
            api_key=os.getenv("DASHSCOPE_API_KEY"),
            model="qwen3-max",
            messages=[{"role": "user", "content": query}],
            enable_search=True,
            result_format="message",
        )
        return resp.output.choices[0].message.content
    except Exception as e:
        return f"搜索失败：{e}"


def get_weather(city: str) -> str:
    """获取城市天气"""
    return f"明天{city}天气小雨，气温0-10度"


agent = create_deep_agent(
    model=chat,
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)

web_agent = create_deep_agent(
    model=chat,
    tools=[web_search],
    system_prompt="""You are an expert researcher. Your job is to conduct thorough research and then write a polished report.


You have access to an internet search tool as your primary means of gathering information.

## `internet_search`

Use this to run an internet search for a given query. You can specify the max number of results to return, the topic, and whether raw content should be included.
""",
)

checkpointer = InMemorySaver()
data_agent = create_deep_agent(
    model=chat,
    system_prompt="你是一个数据分析助手",
    backend=backend,
    checkpointer=checkpointer,
)


def interactive_chat():
    thread_id = uuid.uuid4()
    config = {"configurable": {"thread_id": thread_id}}
    print("数据分析师 deepDataAgent,支持多轮对话模式，输入'exit'退出")
    while True:
        user_input = input("\n你: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        input_message = {
            "role": "user",
            "content": user_input,
        }
        resp = data_agent.stream(
            {"messages": [input_message]},
            config,
            stream_mode="updates",
        )
        for chunk in resp:
            for _, update in chunk.items():
                if (
                    update
                    and (messages := update.get("messages"))
                    and isinstance(messages, list)
                ):
                    for msg in messages:
                        msg.pretty_print()


def download_data():
    """下载数据"""
    paths = [
        "/tmp/daytona/data/sales_data.csv",
        "/tmp/daytona/data/需求报告.md",
        "/tmp/daytona/data/revenue_chart.png",
        "/tmp/daytona/data/sales_chart.png",
    ]
    for remote_path in paths:
        # 使用 base64 通过 stdout 传输文件内容，绕过 bulk-download 接口
        res = backend.execute(f'base64 "{remote_path}"')
        b64 = res.output.strip()
        if not b64:
            print(f"下载失败: {remote_path} 内容为空")
            continue
        local_name = remote_path.split("/")[-1]
        with open(local_name, "wb") as f:
            f.write(base64.b64decode(b64))
        print(f"下载文件 {local_name} 成功")


def main():
    print("Hello from deepagent!")
    # resp = chat.invoke([HumanMessage(content="给我讲个笑话")])
    # print(resp.content)
    # resp = agent.invoke(
    #     {
    #         "messages": {"role": "user", "content": "明天北京天气怎么样"},
    #     }
    # )
    # print(resp["messages"][-1].content)
    # resp = web_agent.invoke(
    #     {
    #         "messages": {"role": "user", "content": "明天成都天气怎么样"},
    #     }
    # )
    # print(resp["messages"][-1].content)
    # interactive_chat()  # 调用多轮对话模式
    download_data()

if __name__ == "__main__":
    main()
