# app.py
import streamlit as st
import requests
import os
import time

# ---------------- 基础配置 ----------------
BACKEND_URL = os.getenv("BACKEND_URL", "http://127.0.0.1:8000")

# ---------------- SessionState 初始化 ----------------
if "initialized" not in st.session_state:
    st.session_state.initialized = False
    st.session_state.backend_ok = False
    st.session_state.uploaded_files = []
    st.session_state.dict_words = []

# ---------------- 与后端同步 ----------------
def sync_with_backend():
   
    if st.session_state.initialized:
        return

    try:
        # 1. 后端连通性
        if requests.get(f"{BACKEND_URL}/status/", timeout=3).status_code == 200:
            st.session_state.backend_ok = True
        else:
            st.session_state.backend_ok = False
            st.sidebar.error("后端返回非 200 状态码", icon="🚨")
            return

        # 2. 文档列表
        r_docs = requests.get(f"{BACKEND_URL}/documents/", timeout=3)
        if r_docs.status_code == 200:
            st.session_state.uploaded_files = r_docs.json()

        # 3. 用户词典
        r_dict = requests.get(f"{BACKEND_URL}/dict/list/", timeout=3)
        if r_dict.status_code == 200:
            st.session_state.dict_words = r_dict.json()

    except requests.exceptions.RequestException:
        st.session_state.backend_ok = False
        st.sidebar.error("连接后端失败，请确认后端已启动。", icon="🔌")

    finally:
        st.session_state.initialized = True

# ---------------- UI 主函数 ----------------
def main():
    st.set_page_config(page_title="智能文档问答系统", layout="wide")
    st.title("📄 智能文档问答系统")
    st.caption("上传 .txt → 语义检索问答；同时支持在线维护专名词典。")

    # 首次加载时同步
    sync_with_backend()

    # ========== 侧边栏 ==========
    with st.sidebar:
        st.header("⚙️ 系统控制")

        # 后端状态指示
        if st.session_state.backend_ok:
            st.success("后端连接正常", icon="✅")
        else:
            st.error("后端连接失败", icon="❌")

        # ---------- 文件上传 ----------
        st.subheader("上传文档")
        up_files = st.file_uploader(
            "选择一个或多个 .txt 文件",
            type="txt",
            accept_multiple_files=True,
            disabled=not st.session_state.backend_ok
        )

        if st.button("上传选中文档", disabled=not st.session_state.backend_ok):
            if up_files:
                bar = st.progress(0, "开始上传...")
                for i, f in enumerate(up_files):
                    msg = st.empty()
                    msg.text(f"上传 {f.name} ...")
                    try:
                        r = requests.post(
                            f"{BACKEND_URL}/upload/",
                            files={'file': (f.name, f.getvalue(), f.type)},
                            timeout=60
                        )
                        if r.status_code == 200:
                            msg.success(f"✓ {f.name} 上传成功", icon="🎉")
                        elif r.status_code == 409:
                            msg.info(f"✓ {f.name} 已存在", icon="ℹ️")
                        else:
                            msg.error(f"{f.name} 失败: {r.text}", icon="🔥")
                    except requests.exceptions.RequestException:
                        msg.error(f"{f.name} 上传超时", icon="⏳")
                        break
                    finally:
                        bar.progress((i + 1) / len(up_files))
                st.success("处理完毕，刷新状态中...")
                time.sleep(1)
                st.session_state.initialized = False
                st.rerun()
            else:
                st.warning("请先选择文件")

        # 已上传文档
        st.markdown("---")
        st.subheader("知识库文档")
        if st.session_state.uploaded_files:
            for fn in st.session_state.uploaded_files:
                col1, col2 = st.columns([0.8, 0.2])
                with col1:
                    st.markdown(f"- `{fn}`")
                with col2:
                    if st.button("删除", key=f"del_{fn}", type="secondary"):
                        try:
                            r = requests.post(
                                f"{BACKEND_URL}/documents/delete/",
                                json={"doc_id": fn},
                                timeout=30
                            )
                            if r.status_code == 200:
                                st.success(f"✓ 文档 {fn} 已删除")
                                time.sleep(1) # 短暂显示成功信息
                                st.session_state.initialized = False
                                st.rerun()
                            else:
                                st.error(f"删除失败: {r.text}")
                        except requests.exceptions.RequestException as e:
                            st.error(f"连接后端失败: {e}")
        else:
            st.info("知识库为空")

        # ---------- 词典维护 ----------
        st.markdown("---")
        st.subheader("📚 词典维护")

        # 输入框：支持多词，用逗号/空格分隔
        new_words_raw = st.text_input(
            "输入新词（支持一次多个，逗号 / 空格分隔）：",
            disabled=not st.session_state.backend_ok
        )

        if st.button("添加词条", disabled=not st.session_state.backend_ok):
            if not new_words_raw.strip():
                st.warning("请输入词条！")
            else:
                words = [w for w in
                         new_words_raw.replace("，", ",").split(",")
                         for w in w.strip().split()]  # 兼容空格
                words = [w for w in words if w]
                try:
                    r = requests.post(
                        f"{BACKEND_URL}/dict/add/",
                        json={"words": words},
                        timeout=10
                    )
                    if r.status_code == 200:
                        st.success(r.json()["message"])
                        # 刷新词典
                        st.session_state.initialized = False
                        st.rerun()
                    else:
                        st.error(f"添加失败: {r.text}")
                except requests.exceptions.RequestException as e:
                    st.error(f"连接后端失败: {e}")

        # 展示当前词典（长列表可滚动）
        with st.expander("查看当前词典词条"):
            if st.session_state.dict_words:
                st.write(", ".join(st.session_state.dict_words))
            else:
                st.info("词典为空")

        # ---------- 系统重置 ----------
        st.markdown("---")
        if st.button("⚠️ 重置系统", disabled=not st.session_state.backend_ok):
            with st.spinner("正在重置后端..."):
                try:
                    r = requests.post(f"{BACKEND_URL}/reset/", timeout=30)
                    if r.status_code == 200:
                        st.success("系统已重置")
                        st.session_state.initialized = False
                        st.rerun()
                    else:
                        st.error(f"重置失败: {r.text}")
                except requests.exceptions.RequestException as e:
                    st.error(f"连接失败: {e}")

    # ========== 主区：问答 ==========
    st.header("💬 提问")
    qa_disabled = (not st.session_state.backend_ok or
                   not st.session_state.uploaded_files)

    question = st.text_input(
        "请输入您的问题：",
        placeholder="例如：介绍一下 TF-IDF 的原理",
        disabled=qa_disabled
    )

    if st.button("提交问题", disabled=qa_disabled, type="primary"):
        if not question.strip():
            st.warning("问题不能为空")
        else:
            with st.spinner("检索中..."):
                try:
                    r = requests.post(f"{BACKEND_URL}/ask/",
                                      json={"query": question.strip()},
                                      timeout=30)
                    if r.status_code == 200:
                        data = r.json()
                        if "answers" in data and data["answers"]:
                            st.success("找到以下信息")
                            for idx, ans in enumerate(data["answers"], 1):
                                with st.container(border=True):
                                    st.markdown(
                                        f"**📌 结果 {idx}**  "
                                        f"(文件: `{ans['doc_id']}`, "
                                        f"相关度: {ans['score']:.2f})")
                                    st.info(ans["answer_chunk"])
                        elif "message" in data:
                            st.info(data["message"])
                        else:
                            st.info("未找到答案")
                    else:
                        st.error(f"查询失败: {r.text}")
                except requests.exceptions.RequestException as e:
                    st.error(f"连接后端失败: {e}")

# ---------------- 入口 ----------------
if __name__ == "__main__":
    main()
