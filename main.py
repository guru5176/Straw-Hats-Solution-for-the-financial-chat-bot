import subprocess
import gradio as gr
import speech_recognition as sr
import re
import os
import io
import tempfile
from typing import Dict, List, Tuple

# ============ CONFIG ============
OLLAMA_CMD = "ollama"
GRANITE_MODEL = "granite3.3:2b"

APP_TITLE = "Granite Budget Assistant"
APP_DESC = (
    "Type or speak your expenses (English). I’ll summarize your budget, "
    "highlight insights, suggest next steps, and draw graphs automatically."
)

# ============ GRANITE ============
def query_granite(prompt: str) -> str:
    try:
        result = subprocess.run(
            [OLLAMA_CMD, "run", GRANITE_MODEL],
            input=prompt,
            capture_output=True,
            text=True,
            check=True,
        )
        out = (result.stdout or "").strip()
        return out if out else "I couldn't generate a response. Try rephrasing."
    except subprocess.CalledProcessError as e:
        err = (e.stderr or "").strip()
        return f"⚠ Granite error: {err or 'Unable to run the model.'}"
    except Exception as e:
        return f"⚠ Unexpected Granite error: {e}"

# ============ PARSER ============
def parse_spending_chunks(text: str) -> Dict[str, int]:
    """
    Accepts:
      - 'rent 12000', 'food 5000'
      - '30% grocery', '30 percent grocery'
      - 'grocery 20 percent', 'student loan 50%'
      - multi-word categories; separators: comma/semicolon/newline/'and'
    Returns {Category: amount_int} (amount treated as weight/percent/amount).
    """
    updates: Dict[str, int] = {}
    if not text or not text.strip():
        return updates

    chunks = re.split(r"(?:,|;|\n| and )", text, flags=re.IGNORECASE)
    for raw in chunks:
        s = raw.strip()
        if not s:
            continue

        m1 = re.search(
            r"(?P<cat>[a-z][a-z\s]+?)\s*[:=-]?\s*(?P<amt>\d+)\s*(?:%|percent)?\b",
            s,
            flags=re.IGNORECASE,
        )
        m2 = re.search(
            r"(?P<amt>\d+)\s*(?:%|percent)?\s+(?P<cat>[a-z][a-z\s]+)\b",
            s,
            flags=re.IGNORECASE,
        )
        m = m1 or m2
        if not m:
            continue

        cat = " ".join(m.group("cat").split()).strip()
        cat = " ".join(w.capitalize() for w in cat.split())
        amt = int(m.group("amt"))
        updates[cat] = updates.get(cat, 0) + amt

    return updates

# ============ SUMMARY & INSIGHTS ============
def build_summary(spending: Dict[str, int]) -> str:
    if not spending:
        return (
            "No spending captured yet.\n\n"
            "Try: Rent 12000, Food 5000, Travel 3000 or 50% savings, 20% grocery, 30% loan."
        )
    total = sum(spending.values())
    lines = [
        f"*Total categories:* {len(spending)}",
        f"*Total (weights/amounts):* {total}",
    ]
    top = sorted(spending.items(), key=lambda kv: kv[1], reverse=True)[:3]
    top_str = ", ".join([f"{k} ({v})" for k, v in top])
    lines.append(f"*Top categories:* {top_str}")
    details = "\n".join([f"- {k}: {v}" for k, v in sorted(spending.items(), key=lambda kv: kv[1], reverse=True)])
    return "\n".join(lines) + "\n\n*Breakdown:*\n" + details

def build_insights(spending: Dict[str, int]) -> str:
    if not spending:
        return "No data yet. Add entries like: Grocery 3000, Rent 12000, Savings 20 percent."

    total = sum(spending.values()) or 1
    flags = []

    # Savings share
    sv = sum(v for k, v in spending.items() if "sav" in k.lower())
    sv_share = (sv / total) * 100
    if sv_share < 15:
        flags.append("🔴 *Savings may be low* (<15%). Try 20–30% target.")
    else:
        flags.append("🟢 *Good savings rate* (≥15%). Keep it up!")

    for k, v in spending.items():
        share = (v / total) * 100
        name = k.lower()
        if any(key in name for key in ["rent", "loan", "debt"]) and share > 35:
            flags.append(f"🔴 *High fixed cost* in *{k}* (~{share:.1f}%). Consider negotiating or restructuring.")
        if any(key in name for key in ["food", "grocery", "dining"]):
            if share > 25:
                flags.append(f"🔴 *Food/Grocery high* (~{share:.1f}%). Try meal planning & bulk buys.")
            elif share < 10:
                flags.append(f"🟢 *Food/Grocery under control* (~{share:.1f}%).")
        if any(key in name for key in ["transport", "travel", "fuel"]):
            if share > 20:
                flags.append(f"🔴 *Transport/Travel high* (~{share:.1f}%). Consider transit/carpool/route planning.")

    if not flags:
        flags.append("🟢 *Spending looks balanced*. Track weekly to spot trends early.")
    return "\n".join([f"- {f}" for f in flags])

# ============ QUICK PROMPTS ============
def generate_quick_prompts(last_user: str, granite_reply: str, summary: str, has_spending: bool) -> List[str]:
    # Prefer to bias suggestions toward actions
    base_defaults = [
        "Show weekly summary",
        "Suggest savings plan",
        "List top expenses",
    ]
    if has_spending:
        base_defaults = [
            "Generate pie chart",
            "Generate bar chart",
            "Suggest savings plan",
        ]
    system_prompt = (
        "You generate 3 SHORT follow-up suggestions a user may click next in a budgeting chat. "
        "Rules: 3–6 words each, actionable, no punctuation at end, no numbering, no quotes."
    )
    user_context = f"User said: {last_user}\nAssistant replied: {granite_reply}\nSnapshot:\n{summary}\nReturn 3 suggestions, one per line."
    txt = query_granite(system_prompt + "\n\n" + user_context)
    lines = [ln.strip("-• ").strip() for ln in txt.splitlines() if ln.strip()]
    lines = [ln for ln in lines if 2 <= len(ln.split()) <= 8]
    uniq = []
    for ln in lines:
        if ln not in uniq:
            uniq.append(ln)
        if len(uniq) == 3:
            break
    for d in base_defaults:
        if len(uniq) < 3 and d not in uniq:
            uniq.append(d)
    return uniq[:3]

# ============ VOICE (EN) ============
recognizer = sr.Recognizer()

def transcribe_audio_file(audio_path: str, language_code: str = "en-US") -> Tuple[str, str]:
    try:
        with sr.AudioFile(audio_path) as source:
            audio = recognizer.record(source)
        text = recognizer.recognize_google(audio, language=language_code)
        return text, ""
    except sr.UnknownValueError:
        return "", "Could not understand audio."
    except sr.RequestError as e:
        return "", f"Speech API error: {e}"
    except Exception as e:
        return "", f"Transcription error: {e}"

# ============ GRAPHS (Pie + Bar) ============
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def _save_matplotlib_fig(save_suffix: str, fig) -> str:
    tf = tempfile.NamedTemporaryFile(delete=False, suffix=save_suffix)
    fig.savefig(tf.name, format=save_suffix.replace(".", ""), dpi=160, bbox_inches="tight")
    plt.close(fig)
    return tf.name

def make_pie(spending: Dict[str, int]) -> str:
    if not spending:
        return None
    labels = list(spending.keys())
    sizes = [max(0, int(v)) for v in spending.values()]
    if not any(sizes):
        return None
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.pie(sizes, labels=labels, autopct="%1.1f%%", startangle=140)
    ax.axis("equal")
    return _save_matplotlib_fig(".png", fig)

def make_bar(spending: Dict[str, int]) -> str:
    if not spending:
        return None
    labels = list(spending.keys())
    sizes = [max(0, int(v)) for v in spending.values()]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, sizes)
    ax.set_ylabel("Amount / Weight")
    ax.set_title("Spending by Category")
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    return _save_matplotlib_fig(".png", fig)

# ============ CORE FLOW ============
def process_message(user_text: str, messages: List[Dict], state: Dict):
    state = state or {"spending": {}, "quick_prompts": ["", "", ""]}

    # Parse & update spending
    updates = parse_spending_chunks(user_text)
    for k, v in updates.items():
        state["spending"][k] = state["spending"].get(k, 0) + v

    # Granite reply (short, references snapshot if present)
    if state["spending"]:
        snapshot = "\n".join([f"{k}: {v}" for k, v in state["spending"].items()])
        prompt = (
            "You are a concise budgeting assistant. "
            "Reply in 2–4 sentences to the user, referencing their spending if relevant. "
            f"Spending snapshot (amounts are weights/percentages or currency):\n{snapshot}\n\n"
            f"User: {user_text}\nAssistant:"
        )
    else:
        prompt = (
            "You are a concise budgeting assistant. "
            "Reply in 2–4 sentences to help the user with budgeting.\n"
            f"User: {user_text}\nAssistant:"
        )
    granite_reply = query_granite(prompt)

    # Build local summary & insights
    summary = build_summary(state["spending"])
    insights = build_insights(state["spending"])

    # Dynamic quick prompts (bias to graphs when we have data)
    suggestions = generate_quick_prompts(user_text, granite_reply, summary, bool(state["spending"]))
    state["quick_prompts"] = suggestions
    q1, q2, q3 = suggestions

    # Auto-generate graphs when spending exists
    pie_path = make_pie(state["spending"]) if state["spending"] else None
    bar_path = make_bar(state["spending"]) if state["spending"] else None

    # Update chat messages (Chatbot type='messages')
    messages = messages + [
        {"role": "user", "content": user_text},
        {"role": "assistant", "content": granite_reply},
    ]

    return (
        messages,
        summary,
        insights,
        gr.update(value=q1),
        gr.update(value=q2),
        gr.update(value=q3),
        pie_path,
        bar_path,
        state,
        gr.update(value=""),  # Clear textbox
    )

def handle_text_send(message_text: str, messages: List[Dict], state: Dict):
    if not message_text or not message_text.strip():
        return messages, "Please type something.", "", gr.update(), gr.update(), gr.update(), None, None, state, gr.update()
    # append as user then process
    messages = messages + [{"role": "user", "content": message_text.strip()}]
    # process_message expects messages without the last user appended (it appends again),
    # so pass messages[:-1] and the text.
    return process_message(message_text.strip(), messages[:-1], state)

def handle_quick_prompt(prompt_text: str, messages: List[Dict], state: Dict):
    user_text = (prompt_text or "").strip()
    if not user_text:
        return messages, "", "", gr.update(), gr.update(), gr.update(), None, None, state, gr.update()
    messages = messages + [{"role": "user", "content": user_text}]
    return process_message(user_text, messages[:-1], state)

def handle_voice(audio_path: str, messages: List[Dict], state: Dict):
    if not audio_path:
        return messages, "No audio provided.", "", gr.update(), gr.update(), gr.update(), None, None, state, gr.update()
    transcript, err = transcribe_audio_file(audio_path, "en-US")
    if err:
        messages = messages + [{"role": "assistant", "content": f"🎤 {err}"}]
        return messages, "", "", gr.update(), gr.update(), gr.update(), None, None, state, gr.update()
    messages = messages + [{"role": "user", "content": transcript}]
    return process_message(transcript, messages[:-1], state)

# ============ LIGHT THEME / WHITE–GREY PROFESSIONAL ============
light_css = """
/* Container width & font */
.gradio-container {
  max-width: 980px !important;
  margin: 0 auto !important;
  font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Helvetica, Arial, "Apple Color Emoji", "Segoe UI Emoji";
}

/* Palette (white + greys, higher contrast text) */
:root {
  --brand-color: #2F3A46;   /* Neutral deep grey for primary actions */
  --brand-hover: #79b7e6;   /* Slightly darker on hover */
  --bg:#2e3436;            /* App background */
  --panel: #ffff00;         /* Cards/panels */
  --text: #ffffff;          /* Almost-black text for max readability */
  --muted: #6B7280;         /* Secondary text */
  --border: #E5E7EB;        /* Subtle borders */
  --shadow: 0 2px 10px rgba(17, 24, 39, 0.06); /* Soft shadow */
}

/* Base background & text */
body, .gradio-container { background: var(--bg); color: var(--text); }

/* Panels & groups */
.gr-box, .gr-panel, .gr-group, .gr-block, .gr-chatbot, .gr-markdown {
  background: var(--panel) !important;
  border: 1px solid var(--border) !important;
  border-radius: 12px !important;
  box-shadow: var(--shadow);
}

/* Buttons */
.gr-button {
  background:#e0d5bf;
  color: #fff !important;
  border: none !important;
  border-radius: 10px !important;
  font-weight: 600 !important;
  padding: 10px 14px !important;
}
.gr-button:hover { background: var(--brand-hover) !important; }
.gr-button:focus { outline: 3px solid rgba(36, 48, 58, 0.25) !important; outline-offset: 2px !important; }

/* Inputs */
.gr-textbox, .gr-textbox textarea, .gr-audio {
  background: #363636 !important;
  border: 1px solid var(--border) !important;
  color: var(--text) !important;
  border-radius: 10px !important;
}

/* Placeholder & secondary text */
::placeholder { color: #9bc6d4 !important; }
.small-note { color: var(--muted); font-size: 12px; }

/* Chatbot height */
.gr-chatbot { height: 460px !important; }

/* Minor spacing improvements for rows */
.gr-row { gap: 12px; }

/* Scrollbar for long chats/content */
::-webkit-scrollbar { width: 10px; height: 10px; }
::-webkit-scrollbar-thumb { background: #C7CDD3; border-radius: 6px; }
::-webkit-scrollbar-track { background: transparent; }
"""

# ============ UI ============
with gr.Blocks(css=light_css, theme=gr.themes.Soft()) as demo:
    gr.Markdown(f"### {APP_TITLE}\n{APP_DESC}")

    state = gr.State({"spending": {}, "quick_prompts": ["Generate pie chart", "Generate bar chart", "Suggest savings plan"]})

    # Chat area (top)
    chat = gr.Chatbot(label="Granite Assistant", height=460, type="messages")

    # Summary & Insights (middle)
    with gr.Row():
        summary_md = gr.Markdown(value="*Budget Summary* will appear here.")
        insights_md = gr.Markdown(value="*Spending Insights* will appear here.")

    # Graphs (bottom: left bar, right pie — keep components as-is but order visually via labels)
    with gr.Row():
        pie_img = gr.Image(label="Pie Chart", type="filepath")
        bar_img = gr.Image(label="Bar Chart", type="filepath")

    # Controls
    with gr.Row():
        txt = gr.Textbox(placeholder="Type here (e.g., 'Rent 12000, Grocery 4000, Savings 20 percent')", scale=4)
        btn_send = gr.Button("Send", scale=1)
        audio = gr.Audio(label="🎤 Voice (English)", sources=["microphone"], type="filepath")
        btn_voice = gr.Button("Transcribe & Send", scale=1)

    # Dynamic Quick Prompts
    with gr.Row():
        qp1 = gr.Button(value="Generate pie chart")
        qp2 = gr.Button(value="Generate bar chart")
        qp3 = gr.Button(value="Suggest savings plan")

    # --- Events ---
    btn_send.click(
        handle_text_send,
        inputs=[txt, chat, state],
        outputs=[chat, summary_md, insights_md, qp1, qp2, qp3, pie_img, bar_img, state, txt],
    )
    txt.submit(
        handle_text_send,
        inputs=[txt, chat, state],
        outputs=[chat, summary_md, insights_md, qp1, qp2, qp3, pie_img, bar_img, state, txt],
    )

    btn_voice.click(
        handle_voice,
        inputs=[audio, chat, state],
        outputs=[chat, summary_md, insights_md, qp1, qp2, qp3, pie_img, bar_img, state, txt],
    )

    qp1.click(
        handle_quick_prompt,
        inputs=[qp1, chat, state],
        outputs=[chat, summary_md, insights_md, qp1, qp2, qp3, pie_img, bar_img, state, txt],
    )
    qp2.click(
        handle_quick_prompt,
        inputs=[qp2, chat, state],
        outputs=[chat, summary_md, insights_md, qp1, qp2, qp3, pie_img, bar_img, state, txt],
    )
    qp3.click(
        handle_quick_prompt,
        inputs=[qp3, chat, state],
        outputs=[chat, summary_md, insights_md, qp1, qp2, qp3, pie_img, bar_img, state, txt],
    )

demo.launch()