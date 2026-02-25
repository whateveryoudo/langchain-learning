import os
from pathlib import Path

import gradio as gr
from dotenv import load_dotenv

from main import DocumentRetriever, RAGChatBot, DASHSCOPE_API_KEY


def build_chatbot() -> RAGChatBot:
    """初始化检索器和 RAG 聊天机器人（用于 Web 界面）"""
    print("=" * 70)
    print("🚀 初始化基于 Gradio 的 RAG Web 聊天界面")
    print("=" * 70)

    # 创建检索器
    retriever = DocumentRetriever()

    # 索引文档（如果已经索引过，Qdrant 会复用集合）
    print("\n[步骤 1/2] 索引文档")
    print("-" * 70)
    retriever.index_documents()

    # 创建 RAG 聊天机器人
    print("\n[步骤 2/2] 初始化千问模型...")
    print("-" * 70)
    chatbot = RAGChatBot(retriever, api_key=DASHSCOPE_API_KEY)
    print("✓ 千问模型初始化成功")

    return chatbot


def create_interface(chatbot: RAGChatBot) -> gr.Blocks:
    """创建 Gradio 界面"""

    def respond(message: str, history: list[list[str]]):
        """
        Gradio ChatInterface 回调函数

        Args:
            message: 本轮用户输入
            history: 历史对话（Gradio 自己维护），这里不强依赖它，
                     因为 RAGChatBot 内部已经有自己的 chat_history。
        """
        answer = chatbot.chat(message, score_threshold=0.1, verbose=False)
        return answer

    chat = gr.ChatInterface(
        fn=respond,
        title="RAG 智能文档助手（千问 + Qdrant）",
        description=(
            "基于本地文档（如 zion.docx）的检索增强问答系统。\n"
            "在输入框中提出与你文档内容相关的问题，例如：\n"
            "“帮我说明下 RuoYi 和技术底座的能力？”"
        ),
        textbox=gr.Textbox(placeholder="请输入你的问题...", lines=2),
        retry_btn="重试",
        undo_btn="撤回",
        clear_btn="清空对话",
    )

    return chat


def main():
    """启动 Gradio Web 应用"""
    # 确保环境变量加载
    load_dotenv()

    if not DASHSCOPE_API_KEY:
        raise ValueError(
            "未设置 DASHSCOPE_API_KEY。请在 .env 或环境变量中配置后再运行：\n"
            "DASHSCOPE_API_KEY=你的千问密钥"
        )

    chatbot = build_chatbot()
    demo = create_interface(chatbot)

    # 默认在本机启动，Gradio 会输出本地访问地址
    demo.launch()


if __name__ == "__main__":
    main()


