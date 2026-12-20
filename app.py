import os
import tempfile
import uuid
import logging
import time
import re
from datetime import datetime

import streamlit as st

from shopping_agent import agent, is_shopping_related, remember_preferences, load_preferences, catalog_reply, message_text

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(page_title="AI Shopping Assistant", page_icon="🛒", layout="wide")

st.title("🛒 AI Shopping Assistant")
st.caption("Tell me what you want — I'll search, rate, and order the best match for you.")

# ---------------------------------------------------------------------------
# Sidebar — shop by image
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Shop by Image")
    st.caption("Upload a photo of a product and I'll find similar items in our store.")

    uploaded_file = st.file_uploader(
        "Upload product image", type=["jpg", "jpeg", "png", "webp"]
    )

    if uploaded_file:
        st.image(uploaded_file, use_container_width=True)

    if uploaded_file and st.button("Find similar products", use_container_width=True):
        suffix = os.path.splitext(uploaded_file.name)[1] or ".jpg"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded_file.getvalue())
            image_path = tmp.name

        prompt = f"I uploaded a product image. Please analyze it and find similar products in the store. Image path: {image_path}"
        st.session_state.messages.append({"role": "user", "content": prompt})
        st.session_state.pending_image = uploaded_file.name
        st.rerun()

# ---------------------------------------------------------------------------
# Chat state
# ---------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []
if "user_id" not in st.session_state:
    st.session_state.user_id = str(uuid.uuid4())


def run_shopping_agent():
    user_id = st.session_state.user_id
    latest = st.session_state.messages[-1]["content"]
    request_started = time.perf_counter()
    log = lambda message: print(f"[{datetime.now().isoformat(timespec='seconds')}] [shopping] {message}", flush=True)
    log(f"request started; message length={len(latest)}")
    stage_started = time.perf_counter()
    if not is_shopping_related(latest, st.session_state.messages[:-1]):
        log(f"LLM input guardrail rejected request ({time.perf_counter() - stage_started:.3f}s)")
        return "I can help with products, ratings, orders, and shopping preferences. What are you looking to shop for?"
    log(f"LLM input guardrail passed ({time.perf_counter() - stage_started:.3f}s)")
    stage_started = time.perf_counter()
    remember_preferences(user_id, latest)
    prefs = load_preferences(user_id)
    log(f"preference read/write complete ({time.perf_counter() - stage_started:.3f}s)")
    context = (f"Active user ID: {user_id}. Saved shopping preferences: {prefs}. "
               "Pass the active user ID to checkout and get_order_history. Apply saved preferences unless this request overrides them.")
    try:
        log("calling agent; waiting for Gemini/model and tool activity")
        stage_started = time.perf_counter()
        result = agent.invoke({"messages": [{"role": "system", "content": context}] + st.session_state.messages})
        log(f"agent returned ({time.perf_counter() - stage_started:.3f}s)")
    except Exception:
        log(f"agent failed after {time.perf_counter() - stage_started:.3f}s; see traceback below")
        logger.exception("Shopping agent invocation failed; trying local catalog fallback")
        direct_reply = catalog_reply(latest, user_id)
        if direct_reply is not None:
            log(f"local catalog fallback returned ({time.perf_counter() - request_started:.3f}s total)")
            return direct_reply
        return (
            "I couldn't complete that request right now. Please try again, or ask for a product category "
            "such as honey, oils, or nuts."
        )
    response = message_text(result["messages"][-1].content).replace("`", "")
    log(f"request finished ({time.perf_counter() - request_started:.3f}s total)")
    return response

# Render history — show a friendlier label for image-search messages
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user" and msg["content"].startswith("I uploaded a product image"):
            filename = msg["content"].split("Image path:")[-1].strip()
            st.markdown(f"Searching by image: **{os.path.basename(filename)}**")
        else:
            st.markdown(msg["content"].replace("$", r"\$"))

# ---------------------------------------------------------------------------
# Run agent if there's an unprocessed message (image upload triggers this)
# ---------------------------------------------------------------------------
if (
    st.session_state.messages
    and st.session_state.messages[-1]["role"] == "user"
    and "pending_image" in st.session_state
):
    with st.chat_message("assistant"):
        with st.spinner("Analyzing image and searching…"):
            response = run_shopping_agent()
        st.markdown(response.replace("$", r"\$"))

    st.session_state.messages.append({"role": "assistant", "content": response})
    del st.session_state.pending_image
    st.rerun()

# ---------------------------------------------------------------------------
# Text input
# ---------------------------------------------------------------------------
if prompt := st.chat_input("e.g. I want organic honey under $15 with 4+ rating"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            response = run_shopping_agent()
        st.markdown(response.replace("$", r"\$"))

    st.session_state.messages.append({"role": "assistant", "content": response})
    st.rerun()
