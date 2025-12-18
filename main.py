# 文件名: main.py

import os
import logging
import asyncio
from typing import AsyncGenerator, Dict, Any, List
import json
import shutil

from fastapi import FastAPI, File, UploadFile, Form, HTTPException, BackgroundTasks
from fastapi.responses import StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
from dotenv import load_dotenv

from langchain_community.llms import Ollama
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain_community.document_loaders import TextLoader, PyPDFLoader

# --- 环境和日志配置 ---
load_dotenv()
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

# --- FastAPI 应用设置 ---
app = FastAPI(
    title="本地知识库问答系统 (高级版)",
    description="一个使用Ollama、LangChain和FastAPI构建的本地RAG应用",
    version="2.1.1",
)

# --- 全局变量和配置 ---
qa_chain = None
memory = None
vectorstore = None
processing_lock = asyncio.Lock()

LLM_MODEL = os.getenv("LLM_MODEL", "gemma2:latest")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
PERSIST_DIRECTORY = os.getenv("PERSIST_DIRECTORY", "db")

# --- 应用启动事件 ---
@app.on_event("startup")
async def startup_event():
    global vectorstore, memory, qa_chain
    logger.info("应用启动，正在初始化...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    llm = Ollama(model=LLM_MODEL)
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True, output_key='answer')

    if os.path.exists(PERSIST_DIRECTORY):
        logger.info(f"从 '{PERSIST_DIRECTORY}' 加载已存在的向量数据库...")
        vectorstore = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
    else:
        logger.warning(f"'{PERSIST_DIRECTORY}' 目录不存在，将创建一个空的向量数据库。请上传文件。")
        os.makedirs(PERSIST_DIRECTORY, exist_ok=True)
        vectorstore = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)

    qa_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        memory=memory,
        return_source_documents=True,
        output_key='answer',
    )
    logger.info("应用初始化完成，已准备就绪。")

# --- 后台文件处理任务 ---
async def process_files_in_background(file_paths: List[str], filenames: List[str], mode: str):
    global vectorstore, qa_chain
    async with processing_lock:
        try:
            logger.info(f"后台任务开始处理 {len(filenames)} 个文件...")
            
            all_docs = []
            for file_path, filename in zip(file_paths, filenames):
                if filename.endswith(".pdf"):
                    loader = PyPDFLoader(file_path)
                else:
                    loader = TextLoader(file_path, encoding='utf-8')
                
                documents = loader.load()
                text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
                docs = text_splitter.split_documents(documents)
                all_docs.extend(docs)
                logger.info(f"已加载并分割文件: {filename}")

            if mode == "overwrite":
                logger.info("覆盖模式：正在清空向量数据库...")
                if vectorstore:
                    vectorstore._client.reset() 
                    logger.info("向量数据库已清空。")
                
                logger.info("正在向已清空的数据库中添加新文档...")
                vectorstore.add_documents(documents=all_docs)

            else: # append mode
                logger.info("追加模式：向现有数据库添加新文档...")
                if vectorstore:
                    vectorstore.add_documents(documents=all_docs)

            embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
            vectorstore = Chroma(persist_directory=PERSIST_DIRECTORY, embedding_function=embeddings)
            qa_chain.retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
            
            logger.info(f"所有文件处理完成并已更新到知识库。")
            for file_path in file_paths:
                os.remove(file_path)
        except Exception as e:
            logger.error(f"后台处理文件时出错: {e}", exc_info=True)

# --- API 端点 ---
@app.post("/upload/")
async def upload_files(
    background_tasks: BackgroundTasks,
    files: List[UploadFile] = File(...),
    mode: str = Form("append")
):
    if processing_lock.locked():
        raise HTTPException(status_code=429, detail="系统正在处理另一个任务，请稍后再试。")

    uploads_dir = "uploads_temp"
    os.makedirs(uploads_dir, exist_ok=True)
    
    file_paths = []
    filenames = []
    for file in files:
        file_path = os.path.join(uploads_dir, file.filename)
        with open(file_path, "wb") as buffer:
            buffer.write(await file.read())
        file_paths.append(file_path)
        filenames.append(file.filename)
    
    background_tasks.add_task(process_files_in_background, file_paths, filenames, mode)
    
    return {"message": f"已接收 {len(filenames)} 个文件，正在后台处理中..."}

@app.post("/delete-doc/")
async def delete_document(filename: str = Form(...)):
    global vectorstore, qa_chain
    if processing_lock.locked():
        raise HTTPException(status_code=429, detail="系统正在处理另一个任务，请稍后再试。")
    
    async with processing_lock:
        try:
            if not vectorstore:
                raise HTTPException(status_code=404, detail="向量数据库未初始化。")

            all_docs = vectorstore.get(include=["metadatas"])
            ids_to_delete = [
                doc_id for doc_id, metadata in zip(all_docs['ids'], all_docs['metadatas'])
                if os.path.basename(metadata.get('source', '')) == filename
            ]

            if not ids_to_delete:
                raise HTTPException(status_code=404, detail=f"未在知识库中找到文件: {filename}")

            logger.info(f"准备从知识库中删除 {len(ids_to_delete)} 个与 '{filename}' 相关的文档片段...")
            vectorstore.delete(ids=ids_to_delete)
            
            qa_chain.retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
            
            logger.info(f"成功删除文件 '{filename}' 及其相关内容。")
            return {"message": f"文件 '{filename}' 已从知识库中成功删除。"}

        except Exception as e:
            logger.error(f"删除文件时出错: {e}", exc_info=True)
            raise HTTPException(status_code=500, detail=f"删除文件时出错: {str(e)}")

@app.get("/status/")
async def get_status():
    return {"processing": processing_lock.locked()}

@app.get("/get-indexed-files/")
async def get_indexed_files():
    if not vectorstore:
        return {"files": []}
    try:
        all_metadatas = vectorstore.get(include=["metadatas"])["metadatas"]
        if not all_metadatas:
            return {"files": []}
        sources = set(meta.get('source', '未知来源') for meta in all_metadatas)
        filenames = [os.path.basename(s) for s in sources if s]
        return {"files": sorted(list(set(filenames)))}
    except Exception as e:
        logger.error(f"获取索引文件列表时出错: {e}")
        return {"files": []}

@app.post("/clear-memory/")
async def clear_memory():
    if memory:
        memory.clear()
        logger.info("对话记忆已清除。")
        return {"message": "对话记忆已成功清除"}
    return HTTPException(status_code=500, detail="记忆模块未初始化。")

@app.post("/ask/")
async def ask(question: str = Form(...)):
    if processing_lock.locked():
        raise HTTPException(status_code=429, detail="知识库正在更新中，请稍后再试。")
    if not qa_chain:
        raise HTTPException(status_code=503, detail="问答链尚未初始化。")

    async def stream_generator() -> AsyncGenerator[str, None]:
        SOURCES_SEPARATOR = "---SOURCES---"
        try:
            result = await qa_chain.ainvoke({"question": question})
            answer = result.get('answer', "抱歉，无法生成答案。")
            source_documents = result.get('source_documents', [])
            cleaned_sources = [{"page_content": doc.page_content, "metadata": doc.metadata} for doc in source_documents]
            yield json.dumps(cleaned_sources)
            yield SOURCES_SEPARATOR
            for char in answer:
                yield char
                await asyncio.sleep(0.01)
        except Exception as e:
            logger.error(f"问答流生成过程中出错: {e}", exc_info=True)
            error_message = json.dumps({"error": f"问答过程中出错: {str(e)}"})
            yield error_message
            yield SOURCES_SEPARATOR

    return StreamingResponse(stream_generator(), media_type="text/event-stream")

# --- 主程序入口 ---
if __name__ == "__main__":
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    uvicorn.run(app, host="127.0.0.1", port=8000)
