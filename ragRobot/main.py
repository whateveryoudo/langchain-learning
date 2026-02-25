"""
文档检索程序 (RAG - Retrieval-Augmented Generation)
支持从文档中检索相关信息，并集成千问大模型进行智能问答
"""

import os
import gradio as gr
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv

from langchain_community.document_loaders import Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.documents import Document
from langchain_qdrant import QdrantVectorStore
from langchain_community.chat_models.tongyi import ChatTongyi
from langchain.messages import HumanMessage, SystemMessage, AIMessage
import dashscope
from qdrant_client import QdrantClient

# 加载环境变量
load_dotenv()

# 配置
DOCS_DIR = Path(__file__).parent / "docs"
QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
COLLECTION_NAME = "documents"
EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DASHSCOPE_API_KEY = os.getenv("DASHSCOPE_API_KEY")


class DocumentRetriever:
    """文档检索器 - 使用 LangChain QdrantVectorStore 封装"""

    def __init__(
        self,
        docs_dir: Path = DOCS_DIR,
        collection_name: str = COLLECTION_NAME,
        embedding_model: str = EMBEDDING_MODEL,
    ):
        """
        初始化文档检索器

        Args:
            docs_dir: 文档目录路径
            collection_name: Qdrant 集合名称
            embedding_model: 嵌入模型名称
        """
        self.docs_dir = docs_dir
        self.collection_name = collection_name

        # 初始化嵌入模型
        print(f"正在加载嵌入模型: {embedding_model}...")
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
            model_kwargs={"device": "cpu"},
        )

        # 初始化 Qdrant 客户端
        qdrant_client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)

        # 使用 LangChain 的 QdrantVectorStore 封装（自动处理集合创建）
        print(f"正在初始化向量存储: {collection_name}...")
        self.vector_store = QdrantVectorStore(
            client=qdrant_client,
            collection_name=collection_name,
            embedding=self.embeddings,
        )
        print(f"✓ 向量存储初始化完成")

        # 保存客户端引用（用于 status 等操作）
        self.client = qdrant_client

        # 初始化文本分割器
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            length_function=len,
        )

    def load_documents(self) -> List[Document]:
        """
        从文档目录加载所有文档

        Returns:
            文档列表
        """
        documents = []

        if not self.docs_dir.exists():
            print(f"文档目录不存在: {self.docs_dir}")
            return documents

        # 加载所有 docx 文件
        docx_files = list(self.docs_dir.glob("*.docx"))

        if not docx_files:
            print(f"在 {self.docs_dir} 中未找到 docx 文件")
            return documents

        print(f"找到 {len(docx_files)} 个文档文件")

        for docx_file in docx_files:
            try:
                print(f"正在加载: {docx_file.name}...")
                loader = Docx2txtLoader(str(docx_file))
                docs = loader.load()

                # 添加元数据
                for doc in docs:
                    doc.metadata["source"] = docx_file.name
                    doc.metadata["file_path"] = str(docx_file)

                documents.extend(docs)
                print(f"  ✓ 成功加载 {len(docs)} 个文档块")
            except Exception as e:
                print(f"  ✗ 加载 {docx_file.name} 时出错: {e}")

        return documents

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """
        将文档分割成小块

        Args:
            documents: 原始文档列表

        Returns:
            分割后的文档列表
        """
        print("正在分割文档...")
        split_docs = self.text_splitter.split_documents(documents)
        print(f"文档已分割为 {len(split_docs)} 个块")
        return split_docs

    def index_documents(self, documents: Optional[List[Document]] = None):
        """
        将文档索引到向量数据库（使用 LangChain 封装）

        Args:
            documents: 要索引的文档列表，如果为 None 则从文档目录加载
        """
        if documents is None:
            documents = self.load_documents()

        if not documents:
            print("没有文档需要索引")
            return

        # 分割文档
        split_docs = self.split_documents(documents)

        # 使用 LangChain 的 add_documents 方法（自动生成向量并存储）
        print(f"正在将 {len(split_docs)} 个文档块索引到向量数据库...")
        self.vector_store.add_documents(documents=split_docs)
        print(f"✓ 成功索引 {len(split_docs)} 个文档块")

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        score_threshold: float = 0.5,
    ) -> List[dict]:
        """
        检索相关文档（使用 LangChain 封装）

        Args:
            query: 查询文本
            top_k: 返回前 k 个结果
            score_threshold: 相似度阈值（0-1，值越大越相似）

        Returns:
            检索结果列表，每个结果包含 text, source, score 等信息
        """
        # 使用 LangChain 的 similarity_search_with_score 方法
        # 注意：LangChain 的 score 是距离（越小越相似），需要转换为相似度
        docs_with_scores = self.vector_store.similarity_search_with_score(
            query=query,
            k=top_k,
        )

        # 格式化结果
        results = []
        for doc, distance in docs_with_scores:
            # LangChain Qdrant 返回的是距离（distance），需要转换为相似度
            # Qdrant 使用余弦距离：distance = 1 - cosine_similarity
            # 所以：similarity = 1 - distance（距离范围通常是 0-2）
            # 确保相似度在 [0, 1] 范围内
            similarity = max(0.0, min(1.0, 1.0 - distance))

            # 只返回满足阈值的结果
            if similarity >= score_threshold:
                results.append(
                    {
                        "text": doc.page_content,
                        "source": doc.metadata.get("source", "unknown"),
                        "file_path": doc.metadata.get("file_path", ""),
                        "score": similarity,
                    }
                )

        return results

    def clear_collection(self):
        """清空集合中的所有数据"""
        try:
            # 删除集合
            self.client.delete_collection(collection_name=self.collection_name)
            print(f"已清空集合: {self.collection_name}")

            # 重新初始化向量存储（会自动创建新集合）
            self.vector_store = QdrantVectorStore(
                client=self.client,
                collection_name=self.collection_name,
                embedding=self.embeddings,
            )
            print(f"✓ 集合已重新创建")
        except Exception as e:
            print(f"清空集合时出错: {e}")


class RAGChatBot:
    """RAG 聊天机器人 - 结合文档检索和千问大模型"""

    def __init__(
        self,
        retriever: DocumentRetriever,
        api_key: str = DASHSCOPE_API_KEY,
        model: str = "qwen-turbo",
    ):
        """
        初始化 RAG 聊天机器人

        Args:
            retriever: 文档检索器实例
            api_key: DashScope API Key
            model: 千问模型名称
        """
        self.retriever = retriever
        self.model = model

        if not api_key:
            raise ValueError(
                "未设置 DASHSCOPE_API_KEY。请在环境变量或 .env 中配置：DASHSCOPE_API_KEY=你的Key"
            )

        self.api_key = api_key
        dashscope.api_key = api_key

        # 初始化千问 ChatTongyi 模型
        # 依赖环境变量 DASHSCOPE_API_KEY（已通过 .env 加载）
        self.llm = ChatTongyi(model=model)

        # 对话历史（不含 system），使用 LangChain 的消息对象
        self.chat_history: list = []
        self.system_prompt = (
            "你是一个智能文档助手，必须基于我提供的【文档片段】回答用户问题。\n"
            "规则：\n"
            "1) 优先从文档片段中提取与问题相关的信息并组织答案\n"
            "2) 允许合理归纳总结，但不要编造文档中不存在的信息\n"
            "3) 如果文档片段与问题完全无关，明确说“根据提供的文档片段无法回答”，并建议用户换关键词或补充文档\n"
            "4) 使用中文回答，条理清晰，可用要点列表\n"
            "输出结构：结论 -> 依据(引用片段编号/来源) -> 补充说明\n"
        )

    def _format_context(self, retrieved_docs: List[dict]) -> str:
        """
        格式化检索到的文档为上下文

        Args:
            retrieved_docs: 检索到的文档列表

        Returns:
            格式化后的上下文文本
        """
        if not retrieved_docs:
            return "未找到相关文档内容。"

        context_parts = []
        for i, doc in enumerate(retrieved_docs, 1):
            context_parts.append(
                f"[文档片段 {i}] 来源: {doc['source']} 相似度: {doc['score']:.4f}\n{doc['text']}\n"
            )

        return "\n".join(context_parts)

    def chat(
        self,
        question: str,
        top_k: int = 5,
        score_threshold: float = 0.1,
        verbose: bool = False,
    ) -> str:
        """
        基于文档检索和千问模型生成回答

        Args:
            question: 用户问题
            top_k: 检索文档数量
            score_threshold: 相似度阈值（降低以提高召回率）
            verbose: 是否显示调试信息

        Returns:
            生成的回答
        """
        # 检索相关文档（先尝试较低阈值）
        retrieved_docs = self.retriever.retrieve(
            query=question,
            top_k=top_k,
            score_threshold=score_threshold,
        )

        # 如果没找到文档，尝试更低的阈值
        if not retrieved_docs and score_threshold > 0:
            if verbose:
                print(f"  未找到文档，尝试降低阈值到 0.0...")
            retrieved_docs = self.retriever.retrieve(
                query=question,
                top_k=top_k,
                score_threshold=0.0,
            )

        if verbose:
            print(f"  检索到 {len(retrieved_docs)} 个相关文档片段")
            if retrieved_docs:
                for i, doc in enumerate(retrieved_docs[:3], 1):
                    print(
                        f"    片段 {i}: 相似度 {doc['score']:.4f}, 来源: {doc['source']}"
                    )

        # 格式化上下文
        context = self._format_context(retrieved_docs)

        # 如果没有找到文档，改进提示词
        if not retrieved_docs:
            context = "未在文档库中找到与问题直接相关的内容。"
        elif verbose:
            # 显示部分上下文内容用于调试
            print(f"  传递给模型的上下文预览（前500字符）:")
            print(f"    {context[:500]}...")

        user_prompt = (
            "以下是系统检索到的相关文档片段（它们是与问题最相关的内容）：\n\n"
            f"{context}\n\n"
            f"用户问题：{question}\n\n"
            "请严格基于【文档片段】回答：先给出结论，再给出依据（引用片段编号/来源），最后给出补充说明。"
        )

        # 构建 LangChain 消息列表
        messages = [SystemMessage(content=self.system_prompt)]
        messages.extend(self.chat_history)
        messages.append(HumanMessage(content=user_prompt))

        if verbose:
            print("  发送给千问的 user prompt 预览（前800字符）:")
            print(f"    {user_prompt[:800]}...")
        try:
            # 使用 LangChain ChatTongyi 调用千问
            resp = self.llm.invoke(messages)
            answer = resp.content if hasattr(resp, "content") else str(resp)

            # 更新对话历史（只保留最近5轮对话）
            self.chat_history.append(HumanMessage(content=question))
            self.chat_history.append(AIMessage(content=answer))
            if len(self.chat_history) > 10:
                self.chat_history = self.chat_history[-10:]

            return answer
        except Exception as e:
            error_msg = f"生成回答时出错: {str(e)}"
            if verbose:
                print(f"  ❌ {error_msg}")
            return error_msg

    def clear_history(self):
        """清空对话历史"""
        self.chat_history = []

    def interactive_chat(self):
        """启动交互式聊天"""
        print("=" * 70)
        print("RAG 智能文档问答系统")
        print("=" * 70)
        print("基于文档检索 + 千问大模型的智能问答")
        print("\n使用说明:")
        print("  - 输入问题，系统会检索相关文档并生成回答")
        print("  - 输入 'quit' 或 'exit' 退出")
        print("  - 输入 'clear' 清空对话历史")
        print("  - 输入 'help' 查看帮助")
        print("-" * 70)

        while True:
            try:
                question = input("\n您: ").strip()

                if not question:
                    continue

                # 处理特殊命令
                if question.lower() in ["quit", "exit", "退出"]:
                    print("\n再见！感谢使用！")
                    break

                if question.lower() in ["clear", "清空"]:
                    self.clear_history()
                    print("✓ 对话历史已清空")
                    continue

                if question.lower() in ["help", "帮助"]:
                    print("\n可用命令:")
                    print("  - quit/exit: 退出程序")
                    print("  - clear: 清空对话历史")
                    print("  - help: 显示帮助信息")
                    print("  - status: 查看文档索引状态")
                    print("  - reindex: 重新索引文档")
                    continue

                if question.lower() in ["status", "状态"]:
                    try:
                        collection_info = self.retriever.client.get_collection(
                            collection_name=self.retriever.collection_name
                        )
                        points_count = collection_info.points_count
                        print(f"\n📊 文档索引状态:")
                        print(f"  - 集合名称: {self.retriever.collection_name}")
                        print(f"  - 已索引文档块数: {points_count}")
                        if points_count == 0:
                            print("  ⚠️  警告: 没有文档被索引，请先运行 'reindex' 命令")
                        print()
                    except Exception as e:
                        print(f"\n❌ 获取状态失败: {e}\n")
                    continue

                if question.lower() in ["reindex", "重新索引"]:
                    print("\n📚 开始重新索引文档...")
                    try:
                        self.retriever.index_documents()
                        print("✓ 文档索引完成\n")
                    except Exception as e:
                        print(f"❌ 索引失败: {e}\n")
                    continue

                # 显示正在处理
                print("\n正在检索相关文档并生成回答...")

                # 生成回答（启用详细模式显示检索信息）
                answer = self.chat(question, score_threshold=0.1, verbose=True)

                # 显示回答
                print(f"\n助手: {answer}")
                print("-" * 70)

            except KeyboardInterrupt:
                print("\n\n程序被用户中断，再见！")
                break
            except Exception as e:
                print(f"\n❌ 发生错误: {str(e)}")
                print("请重试或输入 'quit' 退出")


def create_interface(chatbot: RAGChatBot):
    def respond(message: str, history: list[dict]):
        return chatbot.chat(message, score_threshold=0.1, verbose=False)
         

    return gr.ChatInterface(
        fn=respond,
        title="RAG 智能文档问答系统",
        description="基于文档检索 + 千问大模型的智能问答",
        examples=[
            "技术底座是什么？",
            "和ruoyi对比怎么样?",
            "介绍下集团的ipass",
        ],
    )


def main():
    """主函数 - 启动交互式 RAG 问答系统"""
    print("=" * 70)
    print("🚀 正在初始化 RAG 系统...")
    print("=" * 70)

    # 创建检索器
    retriever = DocumentRetriever()

    # 索引文档
    print("\n[步骤 1/2] 索引文档")
    print("-" * 70)
    retriever.index_documents()

    # 创建 RAG 聊天机器人
    print("\n[步骤 2/2] 初始化千问模型...")
    print("-" * 70)
    try:
        chatbot = RAGChatBot(retriever, api_key=DASHSCOPE_API_KEY)
        interface = create_interface(chatbot)
        print("✓ 千问模型初始化成功")
    except Exception as e:
        print(f"❌ 千问模型初始化失败: {e}")
        print("请检查 DASHSCOPE_API_KEY 是否正确设置")
        return

    # 启动交互式聊天
    print("\n" + "=" * 70)
    interface.launch()


if __name__ == "__main__":
    main()
