"""RAG 基础问答 Demo：文档加载 → 文本切分 → 向量检索 → DeepSeek 生成回答。

使用方法：
    python rag_demo.py build --force
    python rag_demo.py ask "AI智能体有哪些基础组件？"
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings import ZhipuAIEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI
from langchain_text_splitters import RecursiveCharacterTextSplitter

BASE_DIR = Path(__file__).resolve().parent
DOCS_DIR = BASE_DIR / "docs"
DB_DIR = BASE_DIR / "chroma_db"
COLLECTION_NAME = "course_rag"


def load_environment() -> None:
    """从项目根目录的 .env 读取密钥。"""
    load_dotenv(BASE_DIR / ".env")

    missing = []
    if not os.getenv("DEEPSEEK_API_KEY"):
        missing.append("DEEPSEEK_API_KEY")
    if not (os.getenv("ZHIPUAI_API_KEY") or os.getenv("ZHIPU_API_KEY")):
        missing.append("ZHIPUAI_API_KEY")

    if missing:
        raise SystemExit(
            "缺少环境变量：" + "、".join(missing) + "\n"
            "请复制 .env.example 为 .env，并填入真实 API Key。"
        )


def load_documents() -> list[Document]:
    """加载 docs 目录下的 TXT、MD、PDF 文档。"""
    if not DOCS_DIR.exists():
        raise SystemExit(f"找不到文档目录：{DOCS_DIR}")

    supported_suffix = {".txt", ".md", ".pdf"}
    files = sorted(
        path
        for path in DOCS_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in supported_suffix
    )

    if not files:
        raise SystemExit(f"{DOCS_DIR} 里没有 TXT、MD 或 PDF 文档，请先放入课程资料。")

    documents: list[Document] = []

    for file_path in files:
        suffix = file_path.suffix.lower()

        if suffix == ".pdf":
            loader = PyPDFLoader(str(file_path))
        else:
            loader = TextLoader(str(file_path), encoding="utf-8")

        loaded_docs = loader.load()

        # 统一记录来源文件名；PDF 原有的 page 元数据会继续保留。
        for doc in loaded_docs:
            doc.metadata["source_name"] = file_path.name

        documents.extend(loaded_docs)

    return documents


def split_documents(documents: list[Document]) -> list[Document]:
    """把长文档切成适合检索的小块。"""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=80,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )
    return splitter.split_documents(documents)


def get_embeddings() -> ZhipuAIEmbeddings:
    """创建智谱 embedding-3 向量模型。"""
    api_key = os.getenv("ZHIPUAI_API_KEY") or os.getenv("ZHIPU_API_KEY")
    return ZhipuAIEmbeddings(
        model="embedding-3",
        dimensions=1024,
        api_key=api_key,
    )


def build_index(force: bool = False) -> None:
    """读取文档、切分、生成向量并保存到本地 Chroma。"""
    if force and DB_DIR.exists():
        shutil.rmtree(DB_DIR)
        print(f"已删除旧向量库：{DB_DIR}")

    if DB_DIR.exists():
        print("检测到已有向量库。若文档已更新，请运行：")
        print("    python rag_demo.py build --force")
        print("否则继续向原向量库追加内容。")

    documents = load_documents()
    chunks = split_documents(documents)
    embeddings = get_embeddings()

    vector_db = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(DB_DIR),
    )

    print(f"加载文档：{len(documents)} 个文件/页")
    print(f"生成文本块：{len(chunks)} 个")
    print(f"向量库位置：{DB_DIR}")
    print("索引构建完成。")


def get_vector_db() -> Chroma:
    """打开已经构建好的 Chroma 向量库。"""
    if not DB_DIR.exists() or not any(DB_DIR.iterdir()):
        raise SystemExit("还没有向量库，请先运行：python rag_demo.py build --force")

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(DB_DIR),
    )


def format_source(doc: Document, index: int) -> str:
    """把检索片段格式化成带文件名和页码的引用。"""
    source_name = doc.metadata.get("source_name", "未知文件")
    page = doc.metadata.get("page")

    if isinstance(page, int):
        location = f"{source_name} 第 {page + 1} 页"
    else:
        location = source_name

    content = doc.page_content.replace("\n", " ").strip()
    if len(content) > 120:
        content = content[:120] + "……"

    return f"[{index}] {location}：{content}"


def ask(question: str) -> None:
    """检索资料、拼接 Prompt、调用 DeepSeek 生成答案。"""
    question = question.strip()
    if not question:
        raise SystemExit("问题不能为空。")

    vector_db = get_vector_db()
    retriever = vector_db.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 3},
    )

    # 第 1 步：向量检索。
    retrieved_docs = retriever.invoke(question)

    print("\n=== 检索到的资料 ===")
    if not retrieved_docs:
        print("没有检索到相关片段。")
        context = "（无）"
    else:
        for i, doc in enumerate(retrieved_docs, start=1):
            print(format_source(doc, i))

        context = "\n\n".join(
            f"【资料{i}】\n{doc.page_content}"
            for i, doc in enumerate(retrieved_docs, start=1)
        )

    # 第 2 步：把检索结果拼进 Prompt。
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                """你是课程资料问答助手。只能依据下面的【检索资料】回答问题。

要求：
1. 不要使用资料以外的知识编造事实。
2. 如果资料不足以回答问题，直接说“根据现有课程资料无法确定”。
3. 回答要简洁、有条理；引用资料时在句末标注 [1]、[2] 等编号。

【检索资料】
{context}
""",
            ),
            ("human", "{question}"),
        ]
    )

    prompt_value = prompt.invoke({"context": context, "question": question})

    # 第 3 步：调用 DeepSeek 生成回答。
    llm = ChatOpenAI(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-flash"),
        api_key=os.getenv("DEEPSEEK_API_KEY"),
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
        temperature=0,
        timeout=60,
    )

    response = llm.invoke(prompt_value)

    print("\n=== 模型回答 ===")
    print(response.content)

    usage = getattr(response, "usage_metadata", None) or {}
    if usage:
        print(
            "\nToken 消耗："
            f"输入 {usage.get('input_tokens', '未知')}，"
            f"输出 {usage.get('output_tokens', '未知')}，"
            f"总计 {usage.get('total_tokens', '未知')}"
        )


def print_help() -> None:
    print(
        "用法：\n"
        "  python rag_demo.py build [--force]\n"
        "  python rag_demo.py ask \"你的问题\"\n"
    )


def main() -> None:
    load_environment()

    if len(sys.argv) >= 2 and sys.argv[1] == "build":
        build_index(force="--force" in sys.argv)
    elif len(sys.argv) >= 2 and sys.argv[1] == "ask":
        if len(sys.argv) >= 3:
            question = " ".join(sys.argv[2:])
        else:
            question = input("请输入问题：")
        ask(question)
    else:
        print_help()


if __name__ == "__main__":
    main()
