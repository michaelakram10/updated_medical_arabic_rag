import os
import uuid
import streamlit as st

from src.ingestion.loader import DataLoader
from src.ingestion.preprocessor import ArabicPreprocessor
from src.indexing.vector_store import VectorStoreManager
from src.retrieval.retriever import MedicalRetriever
from src.generation.generator import MedicalGenerator
from src.stt.whisper_stt import get_stt
from src.utils.config import Config
import uuid
# ── Page config ────────────────────────────────────────────────
st.set_page_config(page_title="Arabic Medical RAG", page_icon="⚕️", layout="centered")
st.markdown("""
    <style>
    .stChatMessage { direction: RTL; text-align: right; }
    div[data-testid="stMarkdownContainer"] p { text-align: right; direction: RTL; }
    </style>""", unsafe_allow_html=True)

# ── THE FIX: احفظ memory_store في cache_resource مش كـ import ──
# cache_resource بيضمن إن نفس الـ object يفضل في الميموري طول عمر الـ app
@st.cache_resource
def get_memory_store():
    from src.memory.memory_manager import MemoryStore
    return MemoryStore()

# ── Session setup ──────────────────────────────────────────────
if "session_id" not in st.session_state:
    st.session_state.session_id = uuid.uuid4()   # ← UUID object مش string
    


if "messages" not in st.session_state:
    st.session_state.messages = []

# ── الـ memory store محفوظ في cache — مش بيتمسح في الـ rerun ──
memory_store = get_memory_store()
memory = memory_store.get_or_create(st.session_state.session_id)

# ── Heavy models ───────────────────────────────────────────────
@st.cache_resource
def initialize_system():
    if not os.path.exists(Config.VECTOR_STORE_PATH):
        with st.spinner("جارٍ بناء قاعدة المعرفة..."):
            loader = DataLoader()
            preprocessor = ArabicPreprocessor()
            vs_manager = VectorStoreManager()
            df = loader.load_train_data()
            documents = preprocessor.preprocess_dataframe(df)
            chunks = preprocessor.chunk_documents(documents)
            vector_store = vs_manager.create_index(chunks)
            vs_manager.save_index(vector_store)
    return MedicalRetriever(), MedicalGenerator()

# ── Sidebar ────────────────────────────────────────────────────
with st.sidebar:
    st.header("⚙️ الإعدادات")
    st.caption(f"Session ID: `{st.session_state.session_id[:8]}...`")

    turn_count = memory.turn_count
    st.progress(
        turn_count / memory.max_history if memory.max_history > 0 else 0,
        text=f"الذاكرة: {turn_count}/{memory.max_history} محادثات"
    )

    if turn_count > 0:
        with st.expander("🧠 ما يتذكره النظام"):
            for i, turn in enumerate(memory.history, 1):
                st.markdown(f"**[{i}] أنت:** {turn['q']}")
                st.markdown(f"**المساعد:** {turn['a'][:100]}...")
                st.divider()

    if st.button("🗑️ مسح المحادثة والذاكرة"):
        memory.clear()
        st.session_state.messages = []
        st.rerun()

# ── Title ──────────────────────────────────────────────────────
st.title("⚕️ المساعد الطبي العربي")
st.markdown("اطرح سؤالك الطبي كتابةً أو **صوتاً** باللغة العربية.")

# ── Load system ────────────────────────────────────────────────
try:
    retriever, generator = initialize_system()
except Exception as e:
    st.error(f"خطأ في تشغيل النظام: {e}")
    st.stop()

# ── عرض تاريخ المحادثة ────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# ── Voice input ────────────────────────────────────────────────
voice_text = ""
with st.expander("🎙️ إدخال صوتي"):
    audio_input = st.audio_input("اضغط لتسجيل سؤالك بالعربية")
    if audio_input is not None:
        with st.spinner("جارٍ تحويل الصوت إلى نص..."):
            try:
                stt = get_stt(Config.HF_TOKEN)
                raw_bytes = audio_input.read()
                voice_text = stt.transcribe_bytes(raw_bytes)
                st.success(f"**تم التعرف على:** {voice_text}")
            except Exception as e:
                st.error(f"فشل التعرف على الصوت: {e}")

# ── Text input ─────────────────────────────────────────────────
prompt = st.chat_input("اسأل سؤالاً طبياً...") or voice_text or None

# ── Answer ─────────────────────────────────────────────────────
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("جارٍ البحث عن الإجابة..."):
            try:
                docs = retriever.retrieve(prompt, k=5)
                if not docs:
                    docs = retriever.retrieve(prompt, k=15)

                if not docs:
                    response = "عذراً، لم أجد معلومات متعلقة بسؤالك. يرجى إعادة صياغة السؤال."
                else:
                    memory_ctx = memory.get_context_string()
                    response = generator.generate_answer(
                        prompt, docs, memory_context=memory_ctx
                    )

                st.markdown(response)
                st.session_state.messages.append(
                    {"role": "assistant", "content": response}
                )
                memory.add_turn(prompt, response)  # ← بيتحفظ في الـ cached store

            except Exception as e:
                err = "عذراً، حدث خطأ أثناء معالجة طلبك."
                st.error(f"{err}\n\nError: {str(e)}")
                st.session_state.messages.append(
                    {"role": "assistant", "content": err}
                )