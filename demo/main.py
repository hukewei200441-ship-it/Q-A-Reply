# main.py


import os, re, shutil, asyncio, json
from typing import List, Dict, Any
from contextlib import asynccontextmanager

import jieba, jieba.analyse
import joblib, numpy as np
from fastapi import FastAPI, UploadFile, File, HTTPException, BackgroundTasks
from fastapi.responses import JSONResponse, FileResponse
from pydantic import BaseModel, Field
import uvicorn

# ─── 句向量、向量库 ──────────────────────────────────
from sentence_transformers import SentenceTransformer
import faiss                     # pip install faiss-cpu  (或 faiss-gpu)

# ──────────────────── 0. 配置 ───────────────────────
class Settings:
    # 文件与目录
    UPLOAD_DIR       = "uploaded_files"
    INDEX_DIR        = "index_store_vec"
    INDEX_PATH       = os.path.join(INDEX_DIR, "faiss.index")
    META_PATH        = os.path.join(INDEX_DIR, "meta.joblib")

    # 分句 & 检索
    MIN_CHUNK_LEN    = 15       # 每句最短长度
    TOP_K            = 5
    SCORE_THRESHOLD  = 0.3      # 内积阈值（0~1）

    # 模型
    EMB_MODEL_NAME   = "BAAI/bge-small-zh"
    LOCAL_MODEL_DIR  = "model_cache/BAAI_bge_small_zh"
    EMB_BATCH_SIZE   = 64

    # 用户词典
    USER_DICT_PATH   = "user_dict.txt"
    AUTO_DICT_TOPK   = 20       # 自动抽词 topK

settings = Settings()

# ──────────────────── 1. QA 核心 ─────────────────────
class QASystem:
    """
    负责：分句、编码、建索引、检索、持久化
    """
    def __init__(self) -> None:
        # 句向量模型
        print("加载句向量模型 …")
        if os.path.exists(settings.LOCAL_MODEL_DIR):
            print(f"从本地加载模型：{settings.LOCAL_MODEL_DIR}")
            self.model = SentenceTransformer(settings.LOCAL_MODEL_DIR)
        else:
            print(f"本地模型不存在，尝试从 Huggingface 下载：{settings.EMB_MODEL_NAME}")
            self.model = SentenceTransformer(settings.EMB_MODEL_NAME)
        self.vec_dim = self.model.get_sentence_embedding_dimension()

        # FAISS Index（“内积”=归一化后的余弦相似度）
        self.index      = faiss.IndexFlatIP(self.vec_dim)

        # 数据
        self.docs:   Dict[str, str]     = {}   # doc_id -> full text
        self.meta:   List[Dict[str, Any]] = [] # 顺序与 index 行号一一对应
        self.ready   = False

        # 自动抽词
        self.auto_words: set[str] = set()

        # 预置专名词
        for w in ["刘备", "关羽", "张飞", "曹操"]:
            jieba.add_word(w)

        print("QASystem 初始化完成（dim=%d）" % self.vec_dim)

    # ---------- 文本处理 ----------
    def _split_chunks(self, txt: str) -> List[str]:
        """
        简易按标点分句，过滤过短片段
        """
        txt = re.sub(r"([。？！\n\r])", r"\1\n", txt)
        sents = txt.split("\n")
        return [s.strip() for s in sents if len(s.strip()) >= settings.MIN_CHUNK_LEN]

    def _auto_add_words(self, txt: str):
        """
        从全文里抽一些关键词加入 jieba 词典，便于后续分句、调试
        """
        try:
            kws = jieba.analyse.extract_tags(txt, topK=settings.AUTO_DICT_TOPK)
            for w in kws:
                if len(w) >= 2 and w not in self.auto_words:
                    jieba.add_word(w)
                    self.auto_words.add(w)
        except Exception as e:
            print("自动抽词失败：", e)

    # ---------- 文档 & 索引 ----------
    def add_doc_and_update(self, doc_id: str, txt: str):
        """
        增量写入：分句 → encode → index.add()
        """
        if doc_id in self.docs:
            print(f"[QA] {doc_id} 已存在，跳过")
            return
        
        txt_stripped = txt.strip()
        if not txt_stripped:
            print(f"[QA] {doc_id} 内容为空，跳过")
            return

        self.docs[doc_id] = txt
        self._auto_add_words(txt)

        chunks = self._split_chunks(txt)
        
        # [优化] 回退机制: 如果标准分句没有产生任何 chunk，且原文不为空，则将整个原文作为一个 chunk
        if not chunks and txt_stripped:
            chunks = [txt_stripped]
            print(f"[QA] {doc_id} 内容过短，无法按规则分句，已将全文作为单个 Chunk")

        if not chunks:
            print(f"[QA] {doc_id} 无有效句块")
            return

        # 批量编码
        embs = self.model.encode(
            chunks,
            batch_size=settings.EMB_BATCH_SIZE,
            normalize_embeddings=True,
            show_progress_bar=False,
            convert_to_numpy=True
        ).astype("float32")

        # 插入索引
        self.index.add(embs)

        # 保存 meta
        for c in chunks:
            self.meta.append({"doc_id": doc_id, "chunk": c})

        self.ready = True
        self._save_index()
        print(f"[QA] 文档 {doc_id} 已入库，新增 {len(chunks)} 段，索引行数={self.index.ntotal}")

    def delete_doc(self, doc_id: str) -> bool:
        """
        根据 doc_id 删除文档及其在索引中的向量
        """
        if doc_id not in self.docs:
            print(f"[QA] 文档 {doc_id} 不存在，无法删除")
            return False

        # 1. 找到该文档对应的所有向量在 FAISS 中的索引号 (ids)
        indices_to_remove = [i for i, meta in enumerate(self.meta) if meta["doc_id"] == doc_id]
        if not indices_to_remove:
            print(f"[QA] 未在索引中找到 {doc_id} 的向量，可能文件为空或未成功索引")
        else:
            # 2. 从 FAISS 索引中删除这些向量
            # FAISS 的 remove_ids 需要一个 int64 的 numpy 数组
            self.index.remove_ids(np.array(indices_to_remove, dtype=np.int64))
            print(f"[QA] 已从 FAISS 中删除 {len(indices_to_remove)} 个与 {doc_id} 相关的向量")

        # 3. 更新 meta 列表，移除已删除的条目
        self.meta = [meta for meta in self.meta if meta["doc_id"] != doc_id]

        # 4. 从 docs 字典中移除文档记录
        del self.docs[doc_id]

        # 5. 删除磁盘上的物理文件
        fpath = os.path.join(settings.UPLOAD_DIR, doc_id)
        if os.path.exists(fpath):
            os.remove(fpath)
            print(f"[QA] 已删除物理文件 {fpath}")

        # 如果删除后知识库为空，更新 ready 状态
        if self.index.ntotal == 0:
            self.ready = False

        # 6. 保存更新后的索引和 meta
        self._save_index()
        print(f"[QA] 文档 {doc_id} 已被彻底删除，索引行数={self.index.ntotal}")
        return True

    # ---------- 检索 ----------
    def search(self, query: str, top_k: int):
        if not self.ready:
            return []

        q_emb = self.model.encode(
            [query],
            normalize_embeddings=True,
            convert_to_numpy=True
        ).astype("float32")

        # FAISS search
        D, I = self.index.search(q_emb, top_k)   # D: 相似度分数, I: 行号
        sims, idxs = D[0], I[0]

        res = []
        for score, idx in zip(sims, idxs):
            if idx == -1 or score < settings.SCORE_THRESHOLD:
                continue
            meta = self.meta[idx]
            res.append({
                "doc_id":       meta["doc_id"],
                "answer_chunk": meta["chunk"],
                "score":        float(score)
            })
        return res

    # ---------- 持久化 ----------
    def _save_index(self):
        os.makedirs(settings.INDEX_DIR, exist_ok=True)

        # 1) FAISS 二进制索引
        faiss.write_index(self.index, settings.INDEX_PATH)

        # 2) meta 列表 (joblib / pickle)
        joblib.dump({
            "docs":  self.docs,
            "meta":  self.meta,
        }, settings.META_PATH)

    def load_index(self) -> bool:
        """
        若磁盘存在索引则直接加载，返回是否成功
        """
        if not (os.path.exists(settings.INDEX_PATH) and
                os.path.exists(settings.META_PATH)):
            return False
        try:
            self.index = faiss.read_index(settings.INDEX_PATH)
            saved      = joblib.load(settings.META_PATH)
            self.docs  = saved["docs"]
            self.meta  = saved["meta"]
            self.ready = True
            print(f"[QA] 已加载索引，行数={self.index.ntotal}")
            return True
        except Exception as e:
            print("加载索引失败：", e)
            return False

    def reset(self):
        """
        内存与磁盘双重重置
        """
        self.__init__()
        if os.path.isdir(settings.INDEX_DIR):
            shutil.rmtree(settings.INDEX_DIR)
        print("系统和索引已重置")

qa = QASystem()

# ──────────────────── 2. 用户词典 ────────────────────
def load_user_dict():
    if os.path.exists(settings.USER_DICT_PATH):
        jieba.load_userdict(settings.USER_DICT_PATH)
        print("加载用户词典成功")

def append_words(words: List[str]) -> int:
    """
    追加若干词到 user_dict 文件并即时 add_word
    """
    path = settings.USER_DICT_PATH
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    existed = set()
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            existed = {l.strip().split()[0] for l in f if l.strip()}

    added = 0
    with open(path, "a", encoding="utf-8") as f:
        for w in words:
            w = w.strip()
            if not w or w in existed:
                continue
            f.write(w + "\n")
            jieba.add_word(w)
            qa.auto_words.add(w)
            existed.add(w)
            added += 1
    return added

# ──────────────────── 3. 应用生命周期 ─────────────────
@asynccontextmanager
async def life(app: FastAPI):
    print("服务启动中 …")
    load_user_dict()

    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    os.makedirs(settings.INDEX_DIR,  exist_ok=True)

    # 尝试直接加载已存在索引；若无则扫描 upload 目录重建
    if not qa.load_index():
        for fn in os.listdir(settings.UPLOAD_DIR):
            if fn.endswith(".txt"):
                with open(os.path.join(settings.UPLOAD_DIR, fn), "r", encoding="utf-8") as f:
                    qa.add_doc_and_update(fn, f.read())
    yield
    print("服务关闭")

app = FastAPI(title="智能问答系统（句向量版）", lifespan=life)

# ────── 可选静态文件挂载 ──────
if os.path.isdir("static"):
    from fastapi.staticfiles import StaticFiles
    app.mount("/static", StaticFiles(directory="static"), name="static")

    @app.get("/", include_in_schema=False)
    async def index_page():
        return FileResponse("static/index.html")
else:
    @app.get("/", include_in_schema=False)
    async def root_msg():
        return JSONResponse({"message": "API 已启动。未检测到 static 前端目录。"})

# ──────────────────── 4. 数据模型 ────────────────────
class Question(BaseModel):
    query: str

class DeleteReq(BaseModel):
    doc_id: str

class Answer(BaseModel):
    doc_id: str
    answer_chunk: str
    score: float = Field(..., ge=0, le=1)

class AskResp(BaseModel):
    answers: List[Answer]

class MsgResp(BaseModel):
    message: str

class DictReq(BaseModel):
    words: List[str]

# ──────────────────── 5. API 端点 ────────────────────
@app.get("/status/", response_model=Dict[str, Any])
async def status():
    """
    简易健康检查
    """
    return {
        "ready":      qa.ready,
        "docs":       len(qa.docs),
        "chunks":     len(qa.meta),
        "vec_count":  qa.index.ntotal,
        "dict_words": len(qa.auto_words)
    }

@app.get("/documents/", response_model=List[str])
async def documents():
    return sorted(list(qa.docs.keys()))

@app.post("/documents/delete/", response_model=MsgResp)
async def delete_document(req: DeleteReq):
    if not qa.delete_doc(req.doc_id):
        raise HTTPException(status_code=404, detail=f"文档 '{req.doc_id}' 未找到或无法删除")
    return {"message": f"文档 '{req.doc_id}' 已成功删除"}

# ----- 上传 -----
@app.post("/upload/", response_model=MsgResp)
async def upload(file: UploadFile = File(...),
                 tasks: BackgroundTasks = BackgroundTasks()):
    doc_id = os.path.basename(file.filename)  # 防止目录穿越
    fpath  = os.path.join(settings.UPLOAD_DIR, doc_id)
    if os.path.exists(fpath):
        raise HTTPException(409, f"{doc_id} 已存在")
    try:
        with open(fpath, "wb") as fp:
            shutil.copyfileobj(file.file, fp)
        tasks.add_task(process_file, fpath, doc_id)
        return {"message": f"{doc_id} 已上传，后台处理中"}
    except Exception as e:
        if os.path.exists(fpath):
            os.remove(fpath)
        raise HTTPException(500, f"保存失败：{e}")

def process_file(path: str, doc_id: str):
    """
    后台任务：读取文件、增量写入索引
    """
    print("后台处理：", doc_id)
    try:
        with open(path, "r", encoding="utf-8") as f:
            qa.add_doc_and_update(doc_id, f.read())
    except Exception as e:
        print("处理失败：", e)

# ----- 问答 -----
@app.post("/ask/", response_model=AskResp)
async def ask(q: Question):
    if not qa.ready:
        raise HTTPException(400, "系统未就绪")
    loop = asyncio.get_event_loop()
    answers = await loop.run_in_executor(
        None, qa.search, q.query, settings.TOP_K
    )
    return {"answers": answers}   # 可能为空列表

# ----- 重置 -----
@app.post("/reset/", response_model=MsgResp)
async def reset():
    qa.reset()
    if os.path.isdir(settings.UPLOAD_DIR):
        shutil.rmtree(settings.UPLOAD_DIR)
    os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
    return {"message": "系统已重置"}

# ----- 词典接口 -----
@app.post("/dict/add/", response_model=MsgResp)
async def dict_add(req: DictReq):
    if not req.words:
        raise HTTPException(400, "words 不能为空")
    added = append_words(req.words)
    if added == 0:
        return {"message": "词条均已存在，无需添加"}
    return {"message": f"成功添加 {added} 个词条"}

@app.get("/dict/list/", response_model=List[str])
async def dict_list():
    if not os.path.exists(settings.USER_DICT_PATH):
        return []
    with open(settings.USER_DICT_PATH, "r", encoding="utf-8") as f:
        return [l.strip().split()[0] for l in f if l.strip()]

# ──────────────────── 6. 启动 ─────────────────────────
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
