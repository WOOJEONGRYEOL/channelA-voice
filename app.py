import io
import re

import numpy as np
import scipy.io.wavfile as wavfile
import streamlit as st
import streamlit.components.v1 as components

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="채널A AI 싱크 박스",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;800&display=swap');

html, body, .stApp {
    background: linear-gradient(160deg, #080c18 0%, #0d1324 70%, #111827 100%) !important;
    color: #f1f5f9;
    font-family: 'Inter', sans-serif;
}
.block-container { padding-top: 0 !important; max-width: 1280px; }
header[data-testid="stHeader"] { background: transparent; }

/* ─── Studio Header ─── */
.studio-header {
    background: linear-gradient(90deg, #050812, #0d1f45 50%, #050812);
    border-bottom: 1px solid #1e3a6e;
    padding: 24px 40px 18px;
    text-align: center;
}
.studio-logo { font-size: 2.2rem; letter-spacing: 3px; margin-bottom: 4px; }
.studio-title {
    font-size: 1.75rem; font-weight: 800;
    background: linear-gradient(90deg, #60a5fa 0%, #a78bfa 50%, #34d399 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent; background-clip: text;
    margin: 0; letter-spacing: -0.5px;
}
.studio-sub {
    color: #94a3b8; font-size: 0.8rem; margin-top: 5px;
    letter-spacing: 1.2px; text-transform: uppercase;
}
.waveform-bar {
    display: flex; justify-content: center; align-items: flex-end;
    gap: 3px; height: 28px; margin: 10px auto 0; width: 200px;
}
.waveform-bar span {
    display: inline-block; width: 5px; border-radius: 3px 3px 0 0;
    background: linear-gradient(180deg, #60a5fa, #a78bfa);
    opacity: 0.6; animation: wave 1.4s ease-in-out infinite;
}
.waveform-bar span:nth-child(1)  { height: 10px; animation-delay: 0.0s; }
.waveform-bar span:nth-child(2)  { height: 18px; animation-delay: 0.1s; }
.waveform-bar span:nth-child(3)  { height: 26px; animation-delay: 0.2s; }
.waveform-bar span:nth-child(4)  { height: 16px; animation-delay: 0.3s; }
.waveform-bar span:nth-child(5)  { height: 28px; animation-delay: 0.4s; }
.waveform-bar span:nth-child(6)  { height: 22px; animation-delay: 0.5s; }
.waveform-bar span:nth-child(7)  { height: 28px; animation-delay: 0.6s; }
.waveform-bar span:nth-child(8)  { height: 18px; animation-delay: 0.7s; }
.waveform-bar span:nth-child(9)  { height: 24px; animation-delay: 0.8s; }
.waveform-bar span:nth-child(10) { height: 12px; animation-delay: 0.9s; }
.waveform-bar span:nth-child(11) { height: 20px; animation-delay: 1.0s; }
.waveform-bar span:nth-child(12) { height: 14px; animation-delay: 1.1s; }
.waveform-bar span:nth-child(13) { height:  8px; animation-delay: 1.2s; }
@keyframes wave {
    0%, 100% { transform: scaleY(1); opacity: 0.6; }
    50%       { transform: scaleY(0.4); opacity: 1; }
}

/* ─── Tabs ─── */
.stTabs [data-baseweb="tab-list"] {
    background: #080c18; border-bottom: 1px solid #1e3a6e;
    padding: 0 16px; gap: 0; overflow-x: auto;
}
.stTabs [data-baseweb="tab"] {
    color: #94a3b8; font-weight: 600; font-size: 0.88rem;
    padding: 13px 20px; border-radius: 0;
    border-bottom: 2px solid transparent; white-space: nowrap;
}
.stTabs [aria-selected="true"] {
    color: #60a5fa !important;
    border-bottom: 2px solid #3b82f6 !important;
    background: transparent !important;
}
.stTabs [data-baseweb="tab-panel"] { padding: 20px 4px; }

/* ─── Segment text blocks ─── */
.seg-header {
    font-size: 0.72rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 1px; margin-bottom: 6px;
    display: flex; align-items: center; gap: 6px;
}
.seg-dot { width: 8px; height: 8px; border-radius: 50%; display: inline-block; }
.seg-narration-header { color: #10b981; }
.seg-narration-header .seg-dot { background: #10b981; }
.seg-quote-header     { color: #60a5fa; }
.seg-quote-header     .seg-dot { background: #60a5fa; }
.seg-text {
    background: #0d1324; border-radius: 8px;
    padding: 11px 14px; font-size: 0.92rem; line-height: 1.7; margin-bottom: 12px;
}
.seg-text.narration { border-left: 3px solid #10b981; color: #86efac; }
.seg-text.quote     { border-left: 3px solid #60a5fa; color: #93c5fd; font-style: italic; }

/* ─── Control labels ─── */
.ctrl-label {
    font-size: 0.7rem; font-weight: 700; text-transform: uppercase;
    letter-spacing: 0.8px; color: #94a3b8; margin-bottom: 3px;
}

/* ─── Global settings panel ─── */
.global-panel {
    background: linear-gradient(135deg, #0d1f40, #111827);
    border: 1px solid #1e3a6e; border-radius: 14px; padding: 20px;
}
.global-panel h4 {
    color: #60a5fa; font-size: 0.85rem; text-transform: uppercase;
    letter-spacing: 0.8px; margin: 0 0 14px 0;
}
.tag-ref {
    background: #0a0e1a; border: 1px solid #1e1040;
    border-radius: 10px; padding: 12px 14px; margin-top: 14px;
}
.tag-ref h5 {
    color: #a78bfa; font-size: 0.75rem; text-transform: uppercase;
    letter-spacing: 0.5px; margin: 0 0 8px 0;
}
.tag-pill {
    display: inline-block; background: #1a1040;
    border: 1px solid #4c1d95; color: #c4b5fd;
    padding: 2px 9px; border-radius: 6px;
    font-family: 'Courier New', monospace; font-size: 0.8rem;
    margin: 2px 4px 2px 0;
}
.tag-meaning { color: #94a3b8; font-size: 0.75rem; }

/* ─── Download button ─── */
.dl-btn-wrap .stDownloadButton > button {
    background: linear-gradient(90deg, #065f46, #047857) !important;
    color: #fff !important; font-size: 1rem !important;
    font-weight: 700 !important; border-radius: 12px !important;
    padding: 14px 20px !important; border: none !important;
    letter-spacing: 0.3px !important;
}
.dl-btn-wrap .stDownloadButton > button:hover { opacity: 0.88 !important; }

/* ─── Buttons ─── */
.stButton > button {
    background: linear-gradient(90deg, #1d4ed8, #7c3aed) !important;
    color: white !important; border: none !important;
    border-radius: 10px !important; font-weight: 700 !important;
    letter-spacing: 0.3px !important; transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.85 !important; }

/* ─── Selectbox: 닫힌 상태 + 열린 상태 모두 강제 ─── */
/* 컨테이너 배경 */
.stSelectbox > div,
.stSelectbox > div > div,
div[data-baseweb="select"],
div[data-baseweb="select"] > div,
div[data-baseweb="select"] > div > div {
    background-color: #131929 !important;
    color: #e2e8f0 !important;
}
/* 선택된 값 텍스트 */
div[data-baseweb="select"] [data-baseweb="selected-option"],
div[data-baseweb="select"] [data-baseweb="selected-option"] span,
div[data-baseweb="select"] input,
div[data-baseweb="select"] > div > div > div,
div[data-baseweb="select"] > div > div > div > div,
div[data-baseweb="select"] > div > div > div span {
    color: #e2e8f0 !important;
    background-color: #131929 !important;
}
/* 테두리 */
div[data-baseweb="select"] > div {
    border: 1px solid #1e3a6e !important;
    border-radius: 8px !important;
}
div[data-baseweb="select"] > div:focus-within {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 2px rgba(59,130,246,0.2) !important;
}
/* 화살표 아이콘 */
div[data-baseweb="select"] svg { fill: #64748b !important; }
/* 드롭다운 열린 목록 */
ul[data-baseweb="menu"],
ul[data-baseweb="menu"] li,
div[data-baseweb="popover"],
div[data-baseweb="popover"] > div {
    background-color: #131929 !important;
    color: #e2e8f0 !important;
}
ul[data-baseweb="menu"] li { border-bottom: 1px solid #1a2540 !important; }
ul[data-baseweb="menu"] li:hover,
ul[data-baseweb="menu"] [aria-selected="true"] {
    background-color: #1e3a6e !important;
}
ul[data-baseweb="menu"] li span,
ul[data-baseweb="menu"] li div {
    color: #e2e8f0 !important;
}

/* ─── Text area ─── */
.stTextArea textarea {
    background: #0d1324 !important; color: #e2e8f0 !important;
    border: 1px solid #1e3a6e !important; border-radius: 10px !important;
    font-size: 0.95rem !important;
}
.stTextArea textarea:focus {
    border-color: #3b82f6 !important;
    box-shadow: 0 0 0 2px rgba(59,130,246,0.2) !important;
}

/* ─── Success/info ─── */
div[data-testid="stAlert"] { border-radius: 10px !important; }

/* ─── Audio ─── */
audio { border-radius: 10px; width: 100%; }

/* ─── Guide: simple cards ─── */
.guide-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
    gap: 14px; margin-bottom: 20px;
}
.guide-card {
    background: linear-gradient(135deg, #111827, #1a2540);
    border: 1px solid #1e3a6e; border-radius: 14px; padding: 18px 20px;
    display: flex; gap: 14px; align-items: flex-start;
}
.guide-num {
    width: 32px; height: 32px; border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-weight: 800; font-size: 0.9rem; flex-shrink: 0;
    color: #fff;
}
.g1 { background: #3b82f6; } .g2 { background: #10b981; }
.g3 { background: #a78bfa; } .g4 { background: #f59e0b; }
.g5 { background: #2dd4bf; }
.guide-title { font-weight: 700; color: #f1f5f9; font-size: 0.95rem; margin-bottom: 5px; }
.guide-desc  { color: #cbd5e1; font-size: 0.83rem; line-height: 1.6; }
.guide-code  {
    display: inline-block; background: #0d1324; border: 1px solid #1e3a6e;
    border-radius: 5px; padding: 1px 7px; font-family: monospace;
    font-size: 0.82rem; color: #93c5fd; margin: 0 1px;
}
.example-box {
    background: #0d1324; border: 1px solid #1e3a6e; border-left: 3px solid #f59e0b;
    border-radius: 10px; padding: 14px 18px; margin-top: 4px;
}
.example-box p { color: #cbd5e1; font-size: 0.87rem; line-height: 1.7; margin: 0; }

/* ─── Tech info ─── */
.info-card {
    background: linear-gradient(135deg, #111827, #1a2540);
    border: 1px solid #1e3a6e; border-radius: 14px;
    padding: 22px; margin-bottom: 14px;
}
.info-card h3 {
    color: #60a5fa; font-size: 0.9rem; text-transform: uppercase;
    letter-spacing: 0.8px; margin: 0 0 14px 0;
    padding-bottom: 10px; border-bottom: 1px solid #1e3a6e;
}
.info-card p, .info-card li { color: #cbd5e1; font-size: 0.88rem; line-height: 1.7; }
.badge {
    display: inline-block; padding: 4px 13px; border-radius: 20px;
    font-size: 0.76rem; font-weight: 700; margin: 3px 3px;
}
.badge-blue   { background: #172554; color: #60a5fa; border: 1px solid #1e40af; }
.badge-green  { background: #052e16; color: #34d399; border: 1px solid #065f46; }
.badge-purple { background: #1e1b4b; color: #a78bfa; border: 1px solid #4c1d95; }
.badge-amber  { background: #2d1b00; color: #fbbf24; border: 1px solid #92400e; }
.metric-row   { display: flex; gap: 10px; margin: 14px 0; flex-wrap: wrap; }
.metric-card  {
    flex: 1; min-width: 100px; background: #0d1324;
    border: 1px solid #1e3a6e; border-radius: 10px;
    padding: 16px 10px; text-align: center;
}
.metric-val { font-size: 1.7rem; font-weight: 800; color: #60a5fa; line-height: 1.1; }
.metric-lbl { font-size: 0.68rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; margin-top: 4px; }
.arch-item  { display: flex; align-items: flex-start; gap: 12px; margin-bottom: 12px; }
.arch-icon  { font-size: 1.2rem; flex-shrink: 0; margin-top: 2px; }
.arch-name  { color: #f1f5f9; font-weight: 600; font-size: 0.88rem; }
.arch-desc  { color: #94a3b8; font-size: 0.8rem; margin-top: 2px; }
.pipeline-row {
    display: flex; align-items: center; gap: 6px;
    flex-wrap: wrap; margin: 14px 0;
}
.pipe-box {
    background: #0d1324; border: 1px solid #1e3a6e;
    border-radius: 8px; padding: 8px 14px;
    font-size: 0.82rem; color: #e2e8f0; font-weight: 600; text-align: center;
}
.pipe-arrow { color: #1e3a6e; font-size: 1.2rem; }

/* ─── Mobile responsive ─── */
@media (max-width: 768px) {
    .block-container { padding: 0 4px !important; }
    .studio-header   { padding: 16px 16px 12px !important; }
    .studio-logo     { font-size: 1.6rem !important; }
    .studio-title    { font-size: 1.2rem !important; }
    .studio-sub      { font-size: 0.7rem !important; }
    .waveform-bar    { width: 140px !important; }

    /* Stack columns vertically */
    [data-testid="column"] {
        width: 100% !important;
        flex: 1 1 100% !important;
        min-width: 100% !important;
    }

    .stTabs [data-baseweb="tab"] { padding: 10px 12px !important; font-size: 0.78rem !important; }

    .guide-grid { grid-template-columns: 1fr !important; }
    .metric-row { gap: 6px !important; }
    .metric-card { min-width: 80px !important; padding: 12px 6px !important; }
    .metric-val  { font-size: 1.3rem !important; }

    .global-panel { margin-top: 16px; }

    /* Expander full width */
    .streamlit-expanderHeader { font-size: 0.85rem !important; }
}

@media (max-width: 480px) {
    .studio-title { font-size: 1rem !important; letter-spacing: -0.3px !important; }
    .stTabs [data-baseweb="tab"] { padding: 8px 10px !important; font-size: 0.72rem !important; }
    .metric-val { font-size: 1.1rem !important; }
}

/* Divider */
hr { border-color: #1e3a6e !important; margin: 16px 0 !important; }

/* ─── Expander (구간 박스) 다크 처리 ─── */
[data-testid="stExpander"] {
    background: #0d1f40 !important;
    border: 1px solid #1e3a6e !important;
    border-radius: 10px !important;
}
[data-testid="stExpander"] summary,
[data-testid="stExpander"] summary span,
[data-testid="stExpander"] summary p {
    color: #f1f5f9 !important;
    font-weight: 600 !important;
}
[data-testid="stExpander"] > div > div {
    background: transparent !important;
}
[data-testid="stExpander"] svg { color: #94a3b8 !important; }

/* ─── Streamlit 위젯 라벨 밝기 ─── */
[data-testid="stWidgetLabel"] p,
.stSlider label, .stSelectbox label {
    color: #cbd5e1 !important;
}

/* ─── Slider 값 텍스트 ─── */
[data-testid="stTickBarMin"], [data-testid="stTickBarMax"],
[data-testid="stSliderThumbValue"] {
    color: #94a3b8 !important;
}
</style>
""", unsafe_allow_html=True)

# ── Auto-focus on textarea (parent iframe 접근) ───────────────────────────────
components.html("""
<script>
(function() {
    function focus() {
        var ta = window.parent.document.querySelector('textarea');
        if (ta) { ta.focus(); ta.setSelectionRange(0,0); return true; }
        return false;
    }
    if (!focus()) {
        var tries = 0;
        var t = setInterval(function() {
            if (focus() || ++tries > 20) clearInterval(t);
        }, 150);
    }
})();
</script>
""", height=0)

# ── Header ────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="studio-header">
    <div class="studio-logo">🎙️ &nbsp; 📻 &nbsp; 🎚️</div>
    <div class="studio-title">채널A AI 싱크 박스 (Text-To-Sound)</div>
    <div class="studio-sub">Powered by Supertonic TTS · On-Device AI</div>
    <div class="waveform-bar">
        <span></span><span></span><span></span><span></span><span></span>
        <span></span><span></span><span></span><span></span><span></span>
        <span></span><span></span><span></span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Constants ─────────────────────────────────────────────────────────────────
SAMPLE_RATE = 44100
VOICES = {
    "여성 1 · F1": "F1", "여성 2 · F2": "F2", "여성 3 · F3": "F3",
    "여성 4 · F4": "F4", "여성 5 · F5": "F5",
    "남성 1 · M1": "M1", "남성 2 · M2": "M2", "남성 3 · M3": "M3",
    "남성 4 · M4": "M4", "남성 5 · M5": "M5",
}
VOICE_LABELS = list(VOICES.keys())
VOICE_IDS    = list(VOICES.values())
DEFAULT_NARR  = "F1"
DEFAULT_QUOTE = "M1"

LANGUAGES = {
    "🇰🇷 한국어": "ko",
    "🇺🇸 영어": "en",
    "🇯🇵 일본어": "ja",
    "🇩🇪 독일어": "de",
    "🇫🇷 프랑스어": "fr",
    "🇪🇸 스페인어": "es",
    "🇵🇹 포르투갈어": "pt",
    "🇷🇺 러시아어": "ru",
    "🇮🇳 힌디어": "hi",
    "🇮🇹 이탈리아어": "it",
    "🇻🇳 베트남어": "vi",
    "🇸🇦 아랍어": "ar",
    "🇳🇱 네덜란드어": "nl",
    "🇵🇱 폴란드어": "pl",
    "🇹🇷 터키어": "tr",
    "🇺🇦 우크라이나어": "uk",
    "🇸🇪 스웨덴어": "sv",
    "🇩🇰 덴마크어": "da",
    "🇫🇮 핀란드어": "fi",
    "🇬🇷 그리스어": "el",
    "🇨🇿 체코어": "cs",
    "🇸🇰 슬로바키아어": "sk",
    "🇭🇺 헝가리어": "hu",
    "🇷🇴 루마니아어": "ro",
    "🇧🇬 불가리아어": "bg",
    "🇭🇷 크로아티아어": "hr",
    "🇮🇩 인도네시아어": "id",
    "🇱🇹 리투아니아어": "lt",
    "🇱🇻 라트비아어": "lv",
    "🇪🇪 에스토니아어": "et",
    "🌐 자동 감지": "na",
}
LANG_LABELS = list(LANGUAGES.keys())
LANG_CODES  = list(LANGUAGES.values())


# ── TTS loader ────────────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="TTS 엔진 초기화 중…")
def load_tts():
    from supertonic import TTS
    tts = TTS(auto_download=True)
    global SAMPLE_RATE
    SAMPLE_RATE = tts.sample_rate
    return tts


# ── Helpers ───────────────────────────────────────────────────────────────────
def parse_segments(text: str) -> list[dict]:
    segs, last = [], 0
    for m in re.finditer(r'["\u201c]([^"\u201d\n]*)["\u201d]', text):
        before = text[last:m.start()].strip()
        if before:
            segs.append({"type": "narration", "text": before})
        q = m.group(1).strip()
        if q:
            segs.append({"type": "quote", "text": q})
        last = m.end()
    tail = text[last:].strip()
    if tail:
        segs.append({"type": "narration", "text": tail})
    return segs


def default_settings(seg_type: str) -> dict:
    return {"voice": DEFAULT_NARR if seg_type == "narration" else DEFAULT_QUOTE,
            "speed": 1.0, "steps": 8}


def to_wav_bytes(parts: list[np.ndarray], gap_sec: float) -> bytes:
    gap = np.zeros(int(SAMPLE_RATE * gap_sec), dtype=np.float32)
    merged = []
    for i, p in enumerate(parts):
        merged.append(p.astype(np.float32).flatten())
        if i < len(parts) - 1:
            merged.append(gap)
    audio = np.concatenate(merged)
    peak = np.max(np.abs(audio))
    if peak > 0:
        audio = audio / peak * 0.95
    buf = io.BytesIO()
    wavfile.write(buf, SAMPLE_RATE, (audio * 32767).astype(np.int16))
    return buf.getvalue()


# ── 입력 예시 ─────────────────────────────────────────────────────────────────
EXAMPLES = [
    {
        "title": "① 범죄 진술 — 피의자 직접인용",
        "text": '"저는 그날 오후 7시부터 줄곧 집에 있었고 아무도 만나지 않았습니다"',
    },
    {
        "title": "② 나레이션 + 목격자 직접인용",
        "text": '60대 이모씨는 "연기 냄새에 잠을 깼는데 복도가 이미 불길에 휩싸여 있었습니다"라고 당시 상황을 전했습니다.',
    },
    {
        "title": "③ 두 인물 직접인용 + 감정 태그",
        "text": (
            '서래는 "처음부터 좋았습니다. <laugh> 날 책임질 형사가 <breath> 품위 있어서요."라고 말했고, '
            '이에 대해 해준은 "경찰치고는 품위 있다 이건가요? <sigh> 한국인치고는? 남자치고는?"이라고 응수했다.'
        ),
    },
]

# ── Tabs ──────────────────────────────────────────────────────────────────────
tab_main, tab_guide, tab_info = st.tabs([
    "🎙️  음성 생성",
    "📋  사용 가이드",
    "⚙️  기술 사양",
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 · 음성 생성
# ══════════════════════════════════════════════════════════════════════════════
with tab_main:
    col_left, col_right = st.columns([3, 1], gap="large")

    with col_left:
        # 예시 로드 요청 처리 (버튼 클릭 → rerun 전에 세션 반영)
        if st.session_state.get("_load_example"):
            st.session_state["text_input"] = st.session_state.pop("_load_example")

        st.markdown('<div class="ctrl-label">📝 원고 입력 — 직접인용은 "큰따옴표"로 감싸세요</div>',
                    unsafe_allow_html=True)
        text_input = st.text_area(
            label="원고",
            label_visibility="collapsed",
            placeholder=(
                '직접인용은 "큰따옴표"로 감싸주세요.\n'
                '아래 예시 보기에서 샘플 문장을 불러올 수 있습니다.\n\n'
                '예) 검사는 "피고인이 현장에 있었다"고 주장했으며,\n'
                '피고인은 "저는 그날 집에 있었습니다"라고 반박했습니다.'
            ),
            height=160,
            key="text_input",
        )

        # ── 태그 삽입 버튼 (JavaScript로 커서 위치에 삽입) ──
        components.html("""
<style>
* { margin:0; padding:0; box-sizing:border-box; }
body { background:transparent; }
.row  { display:flex; align-items:center; gap:8px; flex-wrap:wrap; padding:3px 0; }
.toggle {
    background:#0f172a; border:1px solid #334155; color:#94a3b8;
    padding:4px 12px; border-radius:6px; font-size:0.8rem;
    font-family:Inter,sans-serif; cursor:pointer; transition:all 0.15s;
}
.toggle:hover { border-color:#60a5fa; color:#60a5fa; }
.tags { display:none; align-items:center; gap:6px; flex-wrap:wrap; }
.tags.open { display:flex; }
.tag-row { display:flex; align-items:center; gap:4px; }
.tag-lbl { color:#c4b5fd; font-family:'Courier New',monospace; font-size:0.8rem; white-space:nowrap; }
.add-btn {
    background:#1a1040; border:1px solid #4c1d95; color:#c4b5fd;
    padding:2px 9px; border-radius:5px; font-size:0.78rem;
    font-family:Inter,sans-serif; cursor:pointer; transition:background 0.15s;
}
.add-btn:hover { background:#2d1b69; color:#e9d5ff; }
</style>
<div class="row">
  <button class="toggle" onclick="toggle()">감정 추가 ▾</button>
  <div class="tags" id="tags">
    <div class="tag-row"><span class="tag-lbl">&lt;laugh&gt;(웃음)</span><button class="add-btn" onclick="ins('&lt;laugh&gt;')">추가</button></div>
    <div class="tag-row"><span class="tag-lbl">&lt;breath&gt;(호흡)</span><button class="add-btn" onclick="ins('&lt;breath&gt;')">추가</button></div>
    <div class="tag-row"><span class="tag-lbl">&lt;sigh&gt;(한숨)</span><button class="add-btn" onclick="ins('&lt;sigh&gt;')">추가</button></div>
  </div>
</div>
<script>
function toggle() {
    var t = document.getElementById('tags');
    t.classList.toggle('open');
}
function ins(tag) {
    var doc = window.parent.document;
    var ta  = doc.querySelector('textarea');
    if (!ta) return;
    ta.focus();
    var s = ta.selectionStart, e = ta.selectionEnd;
    var nv = ta.value.slice(0, s) + tag + ta.value.slice(e);
    var setter = Object.getOwnPropertyDescriptor(
        window.parent.HTMLTextAreaElement.prototype, 'value').set;
    setter.call(ta, nv);
    ta.dispatchEvent(new window.parent.Event('input', { bubbles:true }));
    ta.selectionStart = ta.selectionEnd = s + tag.length;
    ta.focus();
}
</script>
""", height=40)

        # ── 입력 예시 ──
        with st.expander("📄 입력 예시 보기"):
            for i, ex in enumerate(EXAMPLES):
                st.markdown(f"""
<div style="font-size:0.78rem;font-weight:700;color:#60a5fa;margin-bottom:4px;">{ex['title']}</div>
<div style="background:#0d1324;border:1px solid #1e3a6e;border-radius:8px;
            padding:10px 14px;font-size:0.85rem;line-height:1.7;color:#cbd5e1;margin-bottom:6px;">
{ex['text']}
</div>""", unsafe_allow_html=True)
                if st.button("이 예시 사용하기", key=f"ex_{i}"):
                    st.session_state["_load_example"] = ex["text"]
                    st.rerun()

        parse_btn = st.button("🔍 텍스트 분석", type="primary")

        if parse_btn:
            if not text_input.strip():
                st.warning("원고를 입력해 주세요.")
            else:
                segs = parse_segments(text_input)
                if not segs:
                    st.error("따옴표 구간을 찾지 못했습니다. 직접인용을 \"큰따옴표\"로 감싸주세요.")
                else:
                    st.session_state.segments = segs
                    st.session_state.seg_settings = {
                        i: default_settings(s["type"]) for i, s in enumerate(segs)
                    }
                    st.session_state.audio_bytes = None

        segments: list[dict] = st.session_state.get("segments", [])

        if not segments:
            st.markdown("""
<div style="margin-top:36px; text-align:center;">
    <div style="font-size:2.8rem; opacity:0.3;">🎙️</div>
    <div style="color:#94a3b8; font-size:0.88rem; margin-top:8px;">
        원고를 입력하고 <b style="color:#60a5fa;">텍스트 분석</b>을 눌러주세요
    </div>
</div>""", unsafe_allow_html=True)
        else:
            st.markdown(f"""
<div style="display:flex;align-items:center;gap:10px;margin:18px 0 10px;">
    <span style="color:#60a5fa;font-weight:700;font-size:0.82rem;
                 text-transform:uppercase;letter-spacing:0.8px;white-space:nowrap;">
        구간 {len(segments)}개
    </span>
    <span style="flex:1;height:1px;background:#1e3a6e;"></span>
</div>""", unsafe_allow_html=True)

            q_n = n_n = 0
            for i, seg in enumerate(segments):
                is_q = seg["type"] == "quote"
                if is_q:
                    q_n += 1; hdr_cls = "seg-quote-header"; txt_cls = "quote"
                    hdr = f'<span class="seg-dot"></span>직접인용 {q_n}'
                    icon = "🗣️"; label = f"인용 {q_n}"
                else:
                    n_n += 1; hdr_cls = "seg-narration-header"; txt_cls = "narration"
                    hdr = f'<span class="seg-dot"></span>나레이션 {n_n}'
                    icon = "📢"; label = f"나레이션 {n_n}"

                preview = seg["text"][:55] + ("…" if len(seg["text"]) > 55 else "")

                with st.expander(f"{icon} {label} — {preview}", expanded=True):
                    st.markdown(f"""
<div class="seg-header {hdr_cls}">{hdr}</div>
<div class="seg-text {txt_cls}">{seg['text']}</div>""", unsafe_allow_html=True)

                    s = st.session_state.seg_settings[i]
                    c1, c2, c3 = st.columns(3)

                    with c1:
                        st.markdown('<div class="ctrl-label">목소리</div>', unsafe_allow_html=True)
                        vl = st.selectbox("목소리", VOICE_LABELS,
                                          index=VOICE_IDS.index(s["voice"]),
                                          key=f"voice_{i}", label_visibility="collapsed")
                        st.session_state.seg_settings[i]["voice"] = VOICES[vl]

                    with c2:
                        st.markdown('<div class="ctrl-label">속도</div>', unsafe_allow_html=True)
                        sp = st.slider("속도", 0.7, 2.0, s["speed"], 0.05,
                                       format="%.2fx", key=f"speed_{i}",
                                       label_visibility="collapsed")
                        st.session_state.seg_settings[i]["speed"] = sp

                    with c3:
                        st.markdown('<div class="ctrl-label">음질 (Steps)</div>', unsafe_allow_html=True)
                        st_val = st.slider("음질", 5, 12, s["steps"], 1,
                                           key=f"steps_{i}", label_visibility="collapsed",
                                           help="높을수록 자연스럽고 생성 시간 증가")
                        st.session_state.seg_settings[i]["steps"] = st_val

                    if is_q:
                        st.markdown("""
<div style="margin-top:6px;">
    <span style="color:#94a3b8;font-size:0.74rem;text-transform:uppercase;letter-spacing:0.5px;">표현 태그</span>
    &nbsp;
    <span class="tag-pill">&lt;laugh&gt;</span><span class="tag-meaning">웃음</span>&nbsp;
    <span class="tag-pill">&lt;breath&gt;</span><span class="tag-meaning">숨소리</span>&nbsp;
    <span class="tag-pill">&lt;sigh&gt;</span><span class="tag-meaning">한숨</span>
    <span style="color:#94a3b8;font-size:0.74rem;"> — 텍스트 안에 직접 삽입</span>
</div>""", unsafe_allow_html=True)

    # ── 우측 패널 ─────────────────────────────────────────────────────
    with col_right:
        st.markdown('<div class="global-panel">', unsafe_allow_html=True)
        st.markdown('<h4>⚙️ 전체 설정</h4>', unsafe_allow_html=True)
        st.markdown("""
<div style="background:#0d1f40;border:1px solid #1e3a6e;border-left:3px solid #f59e0b;
            border-radius:8px;padding:9px 12px;margin-bottom:14px;
            color:#94a3b8;font-size:0.78rem;line-height:1.5;">
    ⚠️ 아래 설정은 <b style="color:#fbbf24;">음성 생성 시작</b> 전에 완료해주세요.
</div>""", unsafe_allow_html=True)

        st.markdown('<div class="ctrl-label">🌐 언어</div>', unsafe_allow_html=True)
        lang_label = st.selectbox("언어", LANG_LABELS, index=0,
                                  label_visibility="collapsed", key="lang_select")
        selected_lang = LANGUAGES[lang_label]

        st.markdown('<div class="ctrl-label" style="margin-top:12px;">발화 사이 Pause (초)</div>',
                    unsafe_allow_html=True)
        seg_gap = st.slider("발화 사이 Pause", 0.0, 2.0, 0.5, 0.1,
                            label_visibility="collapsed", key="seg_gap",
                            help="나레이션과 인용문 사이에 넣는 Pause")

        st.markdown('<div class="ctrl-label" style="margin-top:10px;">문장 내 Pause (초)</div>',
                    unsafe_allow_html=True)
        chunk_silence = st.slider("문장 내 Pause", 0.0, 1.0, 0.3, 0.05,
                                  label_visibility="collapsed", key="chunk_silence",
                                  help="긴 문장을 나눠 읽을 때 각 구절 사이의 Pause")

        st.markdown('<div class="ctrl-label" style="margin-top:10px;">한 번에 읽을 글자 수</div>',
                    unsafe_allow_html=True)
        chunk_len = st.slider("한 번에 읽을 글자 수", 100, 500, 300, 50,
                              label_visibility="collapsed", key="chunk_len",
                              help="길수록 빠르지만 불안정할 수 있음. 기본값 300 권장")

        st.markdown("""
<div class="tag-ref">
    <h5>🎭 표현 태그</h5>
    <div><span class="tag-pill">&lt;laugh&gt;</span> <span class="tag-meaning">웃음</span></div>
    <div style="margin-top:4px;"><span class="tag-pill">&lt;breath&gt;</span> <span class="tag-meaning">숨소리</span></div>
    <div style="margin-top:4px;"><span class="tag-pill">&lt;sigh&gt;</span> <span class="tag-meaning">한숨</span></div>
</div>
</div>""", unsafe_allow_html=True)

        st.markdown('<div style="margin-top:14px;"></div>', unsafe_allow_html=True)
        generate_btn = st.button("🎵 음성 생성 시작", type="primary",
                                 use_container_width=True,
                                 disabled=not st.session_state.get("segments"))

        if st.session_state.get("audio_bytes"):
            st.markdown("<hr>", unsafe_allow_html=True)
            st.markdown('<div class="ctrl-label">생성된 음성</div>', unsafe_allow_html=True)
            st.audio(st.session_state.audio_bytes, format="audio/wav")
            st.markdown('<div class="dl-btn-wrap">', unsafe_allow_html=True)
            st.download_button(
                "⬇️ WAV 파일 저장하기",
                data=st.session_state.audio_bytes,
                file_name="channelA_voice.wav",
                mime="audio/wav",
                use_container_width=True,
                key="dl_cached",
            )
            st.markdown('</div>', unsafe_allow_html=True)

    # ── 음성 생성 로직 ────────────────────────────────────────────────
    if generate_btn and st.session_state.get("segments"):
        tts = load_tts()
        parts: list[np.ndarray] = []
        segs = st.session_state.segments
        total = len(segs)
        pbar   = st.progress(0.0, text="준비 중…")
        status = st.empty()

        try:
            for i, seg in enumerate(segs):
                lbl = "직접인용" if seg["type"] == "quote" else "나레이션"
                status.markdown(
                    f'<div style="color:#cbd5e1;font-size:0.83rem;">'
                    f'[{i+1}/{total}] {lbl}: {seg["text"][:45]}…</div>',
                    unsafe_allow_html=True)
                pbar.progress(i / total)

                s = st.session_state.seg_settings[i]
                style = tts.get_voice_style(voice_name=s["voice"])
                wav_arr, _ = tts.synthesize(
                    text=seg["text"], voice_style=style, lang=selected_lang,
                    total_steps=s["steps"], speed=s["speed"],
                    max_chunk_length=chunk_len, silence_duration=chunk_silence,
                )
                parts.append(wav_arr.flatten())

            pbar.progress(1.0, text="병합 중…")
            wav_bytes = to_wav_bytes(parts, seg_gap)
            st.session_state.audio_bytes = wav_bytes
            status.empty(); pbar.empty()

            duration = sum(len(p) for p in parts) / SAMPLE_RATE
            st.success(f"✅ 생성 완료  ·  총 {duration:.1f}초")
            st.audio(wav_bytes, format="audio/wav")
            st.markdown('<div class="dl-btn-wrap">', unsafe_allow_html=True)
            st.download_button(
                "⬇️ WAV 파일 저장하기",
                data=wav_bytes,
                file_name="channelA_voice.wav",
                mime="audio/wav",
                use_container_width=True,
                key="dl_fresh",
            )
            st.markdown('</div>', unsafe_allow_html=True)

        except Exception as e:
            status.empty(); pbar.empty()
            st.error(f"오류: {e}")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 · 사용 가이드 (심플)
# ══════════════════════════════════════════════════════════════════════════════
with tab_guide:
    st.markdown("""
<div class="guide-grid">

  <div class="guide-card">
    <div class="guide-num g1">1</div>
    <div>
      <div class="guide-title">📄 원고 입력</div>
      <div class="guide-desc">
        직접인용은 <span class="guide-code">"큰따옴표"</span>로 감싸주세요.<br>
        감정 표현은 태그로 삽입:<br>
        <span class="guide-code">&lt;laugh&gt;</span>
        <span class="guide-code">&lt;breath&gt;</span>
        <span class="guide-code">&lt;sigh&gt;</span>
      </div>
    </div>
  </div>

  <div class="guide-card">
    <div class="guide-num g2">2</div>
    <div>
      <div class="guide-title">🔍 텍스트 자동 분석</div>
      <div class="guide-desc">
        버튼을 누르면 원고가 자동 분리됩니다.<br>
        <span style="color:#10b981;">■</span> 초록 = 나레이션<br>
        <span style="color:#60a5fa;">■</span> 파랑 = 직접인용
      </div>
    </div>
  </div>

  <div class="guide-card">
    <div class="guide-num g3">3</div>
    <div>
      <div class="guide-title">🎚️ 목소리 설정</div>
      <div class="guide-desc">
        구간별로 독립 설정:<br>
        목소리 (F1~F5 / M1~M5)<br>
        속도 (0.7x ~ 2.0x) · 음질 (5~12 steps)
      </div>
    </div>
  </div>

  <div class="guide-card">
    <div class="guide-num g4">4</div>
    <div>
      <div class="guide-title">⚙️ 전체 설정</div>
      <div class="guide-desc">
        구간 간 침묵 · 청크 내 침묵 · 청크 길이를<br>
        우측 패널에서 조정합니다.
      </div>
    </div>
  </div>

  <div class="guide-card">
    <div class="guide-num g5">5</div>
    <div>
      <div class="guide-title">🎵 생성 & 저장</div>
      <div class="guide-desc">
        <b>음성 생성 시작</b> 클릭 →<br>
        재생 확인 후 <b>WAV 파일 저장하기</b><br>
        <span style="color:#94a3b8;font-size:0.78rem;">최초 실행 시 모델 다운로드 1회 (약 268MB)</span>
      </div>
    </div>
  </div>

</div>

<div class="example-box">
  <div style="color:#f59e0b;font-size:0.78rem;font-weight:700;
              text-transform:uppercase;letter-spacing:0.5px;margin-bottom:8px;">
    💡 입력 예시
  </div>
  <p>
    검사는 <span class="guide-code">"피고인이 사건 당일 현장에 있었다는 사실이 CCTV로 확인됐습니다"</span>라고 주장했습니다.
    이에 피고인 측 변호인은 <span class="guide-code">"영상 속 인물이 제 의뢰인이라고 단정할 수 없습니다 &lt;sigh&gt;"</span>라고 반박했으며,
    재판장은 다음 기일을 오는 6월로 지정했습니다.
  </p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 · 기술 사양
# ══════════════════════════════════════════════════════════════════════════════
with tab_info:
    st.markdown("""
<div class="info-card">
    <h3>🤖 모델 · Supertonic v3</h3>
    <p>
        <b style="color:#e2e8f0;">Supertonic 3</b>은 ONNX Runtime 기반의 온디바이스 경량 TTS 모델입니다.
        클라우드 API 없이 로컬 CPU만으로 실시간 대비 <b style="color:#60a5fa;">최대 167배 빠른</b> 음성 합성을 제공합니다.
        입력 텍스트는 외부 서버로 전송되지 않습니다.
    </p>
    <div style="margin-top:10px;">
        <a href="https://huggingface.co/Supertone/supertonic-3" target="_blank"
           style="color:#60a5fa;font-size:0.85rem;">🤗 HuggingFace 모델 카드</a>
        &nbsp;&nbsp;
        <a href="https://github.com/supertone-inc/supertonic-py" target="_blank"
           style="color:#60a5fa;font-size:0.85rem;">📦 supertonic-py GitHub</a>
    </div>
</div>

<div class="info-card">
    <h3>⚡ 성능 지표</h3>
    <div class="metric-row">
        <div class="metric-card">
            <div class="metric-val">167×</div>
            <div class="metric-lbl">실시간 대비 속도</div>
        </div>
        <div class="metric-card">
            <div class="metric-val">99M</div>
            <div class="metric-lbl">파라미터 수</div>
        </div>
        <div class="metric-card">
            <div class="metric-val">31</div>
            <div class="metric-lbl">지원 언어</div>
        </div>
        <div class="metric-card">
            <div class="metric-val">10</div>
            <div class="metric-lbl">내장 보이스</div>
        </div>
        <div class="metric-card">
            <div class="metric-val">44.1k</div>
            <div class="metric-lbl">샘플레이트 (Hz)</div>
        </div>
    </div>
    <p style="color:#94a3b8;font-size:0.8rem;margin:0;">* M4 Pro CPU 기준 · GPU 불필요 · 완전 오프라인 동작</p>
</div>

<div class="info-card">
    <h3>🔬 추론 파이프라인</h3>
    <div class="pipeline-row">
        <div class="pipe-box">텍스트 입력</div>
        <div class="pipe-arrow">→</div>
        <div class="pipe-box">Text Encoder<br><span style="color:#94a3b8;font-size:0.72rem;">ConvNeXt</span></div>
        <div class="pipe-arrow">→</div>
        <div class="pipe-box">Latent Denoiser<br><span style="color:#94a3b8;font-size:0.72rem;">Flow-matching</span></div>
        <div class="pipe-arrow">→</div>
        <div class="pipe-box">Duration Predictor</div>
        <div class="pipe-arrow">→</div>
        <div class="pipe-box">Voice Decoder<br><span style="color:#94a3b8;font-size:0.72rem;">Vocoder</span></div>
        <div class="pipe-arrow">→</div>
        <div class="pipe-box">WAV 출력</div>
    </div>
    <div style="margin-top:12px;">
        <div class="arch-item">
            <div class="arch-icon">🔤</div>
            <div><div class="arch-name">Text Encoder (ConvNeXt)</div>
            <div class="arch-desc">텍스트 토큰 → 음성 잠재 벡터. 화자 임베딩(style_ttl)으로 목소리 정체성 주입.</div></div>
        </div>
        <div class="arch-item">
            <div class="arch-icon">🌊</div>
            <div><div class="arch-name">Latent Denoiser (Flow-matching)</div>
            <div class="arch-desc">노이즈 → 음성 잠재 벡터 반복 정제. steps 수로 품질↔속도 트레이드오프 제어.</div></div>
        </div>
        <div class="arch-item">
            <div class="arch-icon">⏱️</div>
            <div><div class="arch-name">Duration Predictor</div>
            <div class="arch-desc">음절별 발화 시간 예측. speed 파라미터로 전체 발화 속도 스케일링.</div></div>
        </div>
        <div class="arch-item">
            <div class="arch-icon">🔊</div>
            <div><div class="arch-name">Voice Decoder (Vocoder)</div>
            <div class="arch-desc">잠재 벡터 → 44.1kHz 16-bit PCM 파형. ONNX Runtime으로 CPU 최적화 추론.</div></div>
        </div>
    </div>
</div>

<div class="info-card">
    <h3>🎛️ 제어 파라미터</h3>
    <table style="width:100%;border-collapse:collapse;font-size:0.85rem;">
        <thead>
            <tr style="color:#60a5fa;border-bottom:1px solid #1e3a6e;">
                <th style="text-align:left;padding:6px 10px;">파라미터</th>
                <th style="text-align:left;padding:6px 10px;">범위</th>
                <th style="text-align:left;padding:6px 10px;">설명</th>
            </tr>
        </thead>
        <tbody style="color:#94a3b8;">
            <tr style="border-bottom:1px solid #1a2540;">
                <td style="padding:7px 10px;"><code style="color:#c4b5fd;">voice_style</code></td>
                <td style="padding:7px 10px;">F1~F5 / M1~M5</td>
                <td style="padding:7px 10px;">화자 임베딩 (여성 5종 + 남성 5종)</td>
            </tr>
            <tr style="border-bottom:1px solid #1a2540;">
                <td style="padding:7px 10px;"><code style="color:#c4b5fd;">speed</code></td>
                <td style="padding:7px 10px;">0.7 ~ 2.0</td>
                <td style="padding:7px 10px;">발화 속도 배율 (기본 1.05)</td>
            </tr>
            <tr style="border-bottom:1px solid #1a2540;">
                <td style="padding:7px 10px;"><code style="color:#c4b5fd;">total_steps</code></td>
                <td style="padding:7px 10px;">5 ~ 12</td>
                <td style="padding:7px 10px;">Flow-matching 반복 횟수 (기본 8)</td>
            </tr>
            <tr style="border-bottom:1px solid #1a2540;">
                <td style="padding:7px 10px;"><code style="color:#c4b5fd;">silence_duration</code></td>
                <td style="padding:7px 10px;">0.0 ~ 1.0s</td>
                <td style="padding:7px 10px;">청크 간 무음 길이</td>
            </tr>
            <tr style="border-bottom:1px solid #1a2540;">
                <td style="padding:7px 10px;"><code style="color:#c4b5fd;">max_chunk_length</code></td>
                <td style="padding:7px 10px;">100 ~ 500자</td>
                <td style="padding:7px 10px;">단일 추론 최대 문자 수</td>
            </tr>
            <tr>
                <td style="padding:7px 10px;"><code style="color:#c4b5fd;">표현 태그</code></td>
                <td style="padding:7px 10px;">텍스트 내 삽입</td>
                <td style="padding:7px 10px;">&lt;laugh&gt; &lt;breath&gt; &lt;sigh&gt;</td>
            </tr>
        </tbody>
    </table>
</div>

<div class="info-card">
    <h3>📜 라이선스</h3>
    <div style="margin-bottom:12px;">
        <span class="badge badge-blue">모델 가중치: OpenRAIL-M</span>
        <span class="badge badge-green">라이브러리: MIT</span>
        <span class="badge badge-amber">✅ 상업적 이용 허용</span>
    </div>
    <p>
        <b style="color:#e2e8f0;">OpenRAIL-M</b> — 모델 가중치 라이선스.
        뉴스 제작·방송 등 <b style="color:#34d399;">상업적 이용 가능</b>.
        허위정보 생성·무단 음성 합성 등 남용은 금지.<br>
        <b style="color:#e2e8f0;">MIT</b> — supertonic-py 코드 라이선스. 수정·재배포·상업적 사용 자유.
    </p>
    <div style="margin-top:12px;">
        <span class="badge badge-purple">Python 3.14</span>
        <span class="badge badge-blue">Streamlit 1.57</span>
        <span class="badge badge-green">supertonic 1.2.3</span>
        <span class="badge badge-blue">ONNX Runtime 1.26</span>
    </div>
</div>
""", unsafe_allow_html=True)

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="text-align:center; color:#94a3b8; font-size:0.8rem;
            padding:20px 0 8px; border-top:1px solid #1e3a6e; margin-top:24px;">
    수정·보완·개선 문의는 지니어스 메일
    <a href="mailto:passio@" style="color:#60a5fa; text-decoration:none;">passio@</a>
    또는 내선번호 <span style="color:#cbd5e1; font-weight:600;">0924</span>로 주시기 바랍니다.
</div>
""", unsafe_allow_html=True)
