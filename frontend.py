# 文件名: frontend.py

import streamlit as st
import requests
import time
import json
import os

# --- 后端 API 的地址 ---
BACKEND_URL = "http://127.0.0.1:8000"

# --- 页面配置 ---
st.set_page_config(
    page_title="本地化智能问答系统 v2.1",
    page_icon="📚",
    layout="wide"
)

# --- Session State 初始化 ---
if 'messages' not in st.session_state:
    st.session_state.messages = []
if 'indexed_files' not in st.session_state:
    st.session_state.indexed_files = []
if 'processing' not in st.session_state:
    st.session_state.processing = False

# --- API 调用函数 ---
def get_indexed_files():
    try:
        response = requests.get(f"{BACKEND_URL}/get-indexed-files/")
        if response.status_code == 200:
            st.session_state.indexed_files = response.json().get("files", [])
        else:
            st.error("无法获取知识库文件列表。")
    except requests.RequestException:
        st.error("连接后端失败，无法获取文件列表。")

def clear_chat_history():
    st.session_state.messages = []
    try:
        requests.post(f"{BACKEND_URL}/clear-memory/")
    except requests.RequestException:
        st.warning("无法清除后端记忆，但本地对话已重置。")

# --- 页面标题 ---
st.title("📚 本地化智能问答系统 v2.1")
st.write("多文件上传与删除 | 对话记忆 | 后台处理 | 持久化知识库")

# --- 侧边栏 ---
with st.sidebar:
    st.header("🗂️ 知识库管理")

    upload_mode = st.radio(
        "上传模式:",
        ('追加到知识库', '覆盖知识库'),
        help="`追加`: 将新文档内容加入现有知识库。\n`覆盖`: 清空现有知识库，只使用新文档。"
    )
    
    uploaded_files = st.file_uploader(
        "上传 .txt 或 .pdf 文档", 
        type=["txt", "pdf"], 
        accept_multiple_files=True,
        disabled=st.session_state.processing
    )
    
    if st.button("处理文档", disabled=st.session_state.processing or not uploaded_files):
        mode_map = {'追加到知识库': 'append', '覆盖知识库': 'overwrite'}
        files_payload = [('files', (f.name, f.getvalue(), f.type)) for f in uploaded_files]
        data = {'mode': mode_map[upload_mode]}
        
        with st.spinner(f'正在上传 {len(uploaded_files)} 个文件...'):
            try:
                response = requests.post(f"{BACKEND_URL}/upload/", files=files_payload, data=data)
                if response.status_code == 200:
                    st.info(response.json().get("message", "文件已开始后台处理。"))
                    st.session_state.processing = True
                else:
                    st.error(f"上传失败: {response.json().get('detail', response.text)}")
            except requests.exceptions.RequestException as e:
                st.error(f"连接后端失败: {e}")

    if st.session_state.processing:
        with st.spinner("后台正在处理文档，请稍候..."):
            status_placeholder = st.empty()
            while st.session_state.processing:
                try:
                    status_response = requests.get(f"{BACKEND_URL}/status/")
                    if status_response.status_code == 200:
                        is_processing = status_response.json().get("processing", False)
                        if not is_processing:
                            st.session_state.processing = False
                            st.success("文档处理完成！")
                            time.sleep(1)
                            status_placeholder.empty()
                            st.rerun()
                        else:
                            status_placeholder.info("处理中，请勿关闭页面...")
                            time.sleep(3)
                    else:
                        st.error("无法获取处理状态。")
                        st.session_state.processing = False
                except requests.RequestException:
                    st.error("连接后端失败，无法获取状态。")
                    st.session_state.processing = False

    st.markdown("---")
    st.header("💬 对话控制")
    if st.button("开始新对话"):
        clear_chat_history()
        st.rerun()

    st.markdown("---")
    st.header("📄 库内文档")
    if st.button("刷新列表"):
        get_indexed_files()
    
    if not st.session_state.indexed_files:
        st.info("知识库为空。")
    else:
        for filename in st.session_state.indexed_files:
            col1, col2 = st.columns([0.8, 0.2])
            with col1:
                st.text(filename)
            with col2:
                if st.button("删除", key=f"delete_{filename}", use_container_width=True):
                    with st.spinner(f"正在删除 {filename}..."):
                        try:
                            response = requests.post(f"{BACKEND_URL}/delete-doc/", data={"filename": filename})
                            if response.status_code == 200:
                                st.success(f"'{filename}' 已删除。")
                                get_indexed_files()
                                time.sleep(1)
                                st.rerun()
                            else:
                                st.error(f"删除失败: {response.json().get('detail', '未知错误')}")
                        except requests.RequestException as e:
                            st.error(f"连接后端失败: {e}")

# --- 主交互区 ---
if not st.session_state.messages:
    get_indexed_files()

st.header("🤖 开始提问")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if "sources" in message and message["sources"]:
            with st.expander("参考来源"):
                for source in message["sources"]:
                    source_name = source.get('metadata', {}).get('source', 'N/A')
                    page_content = source.get('page_content', 'N/A')
                    st.info(f"**来源: {os.path.basename(source_name)}**\n\n> {page_content}")

if prompt := st.chat_input("请输入您的问题...", disabled=st.session_state.processing):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response_content = ""
        sources_json = ""
        sources_received = False
        SOURCES_SEPARATOR = "---SOURCES---"

        try:
            with requests.post(f"{BACKEND_URL}/ask/", data={"question": prompt}, stream=True) as r:
                if r.status_code != 200:
                    error_detail = r.json().get("detail", "未知错误")
                    st.error(f"请求失败: {error_detail}")
                    st.session_state.messages.append({"role": "assistant", "content": f"出现错误: {error_detail}"})
                else:
                    for chunk in r.iter_content(chunk_size=None, decode_unicode=True):
                        if not sources_received:
                            if SOURCES_SEPARATOR in chunk:
                                parts = chunk.split(SOURCES_SEPARATOR)
                                sources_json += parts[0]
                                full_response_content += parts[1]
                                sources_received = True
                            else:
                                sources_json += chunk
                        else:
                            full_response_content += chunk
                        
                        message_placeholder.markdown(full_response_content + "▌")
                    message_placeholder.markdown(full_response_content)

            final_sources = []
            if sources_json:
                try:
                    final_sources = json.loads(sources_json)
                except json.JSONDecodeError:
                    st.warning("无法解析参考来源。")
            
            if final_sources:
                with st.expander("参考来源"):
                    for source in final_sources:
                        source_name = source.get('metadata', {}).get('source', 'N/A')
                        page_content = source.get('page_content', 'N/A')
                        st.info(f"**来源: {os.path.basename(source_name)}**\n\n> {page_content}")
            
            st.session_state.messages.append({
                "role": "assistant", 
                "content": full_response_content,
                "sources": final_sources
            })

        except requests.exceptions.RequestException as e:
            st.error(f"无法连接到后端服务。错误: {e}")
            st.session_state.messages.append({"role": "assistant", "content": "无法连接到后端服务。"})
