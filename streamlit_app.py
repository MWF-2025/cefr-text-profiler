"""
CEFR Text Profiler — Streamlit App
===================================
Analyses English text for grammar and vocabulary complexity
against CEFR levels using the POLKE API and English Vocabulary Profile.

Deploy: Streamlit Community Cloud (connect to GitHub repo)
Requirements: see requirements.txt
"""

import streamlit as st
import pandas as pd
import requests
import re
import spacy
from collections import Counter, defaultdict

# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="CEFR Text Profiler",
    page_icon="📊",
    layout="centered",
)

# ============================================================
# CONSTANTS
# ============================================================

LEVELS = ['A1', 'A2', 'B1', 'B2', 'C1', 'C2']
BANDS = ['A1', 'A2', 'B1', 'B2', 'C']
LEVEL_ORDER = {'A1': 1, 'A2': 2, 'B1': 3, 'B2': 4, 'C1': 5, 'C2': 6}
BAND_ORDER = {'A1': 0, 'A2': 1, 'B1': 2, 'B2': 3, 'C': 4}

TIER1_FILTER = {67, 68, 69, 70, 275, 277, 278, 279, 586, 587, 588, 860, 1058}

POLKE_URL = "https://polke.kibi.group/extractor"
MAX_TEXT_LENGTH = 6000

GRAMMAR_BASELINES = {
    'A1': {'A1': 46.7, 'A2': 29.9, 'B1': 14.5, 'B2': 7.2, 'C': 1.6},
    'A2': {'A1': 43.2, 'A2': 31.6, 'B1': 16.2, 'B2': 7.2, 'C': 1.8},
    'B1': {'A1': 38.1, 'A2': 32.2, 'B1': 18.8, 'B2': 8.5, 'C': 2.4},
    'B2': {'A1': 33.3, 'A2': 31.8, 'B1': 21.2, 'B2': 10.3, 'C': 3.4},
}

VOCAB_BASELINES = {
    'A1': {'A1': 78.9, 'A2': 13.9, 'B1': 6.0, 'B2': 0.8, 'C': 0.4},
    'A2': {'A1': 70.1, 'A2': 22.1, 'B1': 5.8, 'B2': 1.6, 'C': 0.4},
    'B1': {'A1': 55.9, 'A2': 25.2, 'B1': 13.7, 'B2': 4.1, 'C': 1.1},
    'B2': {'A1': 42.8, 'A2': 22.4, 'B1': 19.3, 'B2': 11.6, 'C': 4.0},
}

BAND_COLORS = {
    'A1': '#5DCAA5',
    'A2': '#97C459',
    'B1': '#EF9F27',
    'B2': '#E24B4A',
    'C':  '#7F77DD',
}

FUNCTION_WORDS = {
    'the','a','an','is','are','was','were','am','be','been','being',
    'do','does','did','done','doing','have','has','had','having',
    'will','would','shall','should','can','could','may','might','must',
    'not','no','nor',"n't",'and','or','but','so','yet',
    'i','me','my','mine','myself','you','your','yours','yourself','yourselves',
    'he','him','his','himself','she','her','hers','herself',
    'it','its','itself','we','us','our','ours','ourselves',
    'they','them','their','theirs','themselves',
    'this','that','these','those',
    'who','whom','whose','which','what','where','when','why','how',
    'to','of','in','on','at','for','with','from','by','about',
    'as','into','through','during','before','after','above','below',
    'between','under','over','up','down','out','off','since','until',
    'if','then','than','because','while','although','though','unless',
    'whether','once',
    'there','here','very','too','also','just','only','more','most',
    'quite','rather',
    'some','any','each','every','all','both','few','many','much',
    'such','own','other','another',
}

# ============================================================
# LOAD MODELS AND DATA (cached)
# ============================================================

@st.cache_resource
def load_spacy():
    return spacy.load("en_core_web_sm")

@st.cache_resource
def load_evp():
    df = pd.read_excel("EVP_Complete_ALL.xlsx")
    single_words = df[~df['Part of Speech'].isin(['phrase', 'phrasal verb'])]
    word_min_level = {}
    for _, row in single_words.iterrows():
        word = str(row['Base Word']).lower().strip()
        level = row['Level']
        if word not in word_min_level or LEVEL_ORDER[level] < LEVEL_ORDER[word_min_level[word]]:
            word_min_level[word] = level
    return word_min_level

@st.cache_resource
def load_egp():
    df = pd.read_excel("egp_list.xlsx")
    return {
        'level': dict(zip(df['EGP_ID'], df['Level'])),
        'category': dict(zip(df['EGP_ID'], df['SuperCategory'])),
        'cando': dict(zip(df['EGP_ID'], df['Can-do statement'])),
    }

# ============================================================
# ANALYSIS FUNCTIONS
# ============================================================

def clean_text_for_api(text):
    replacements = {
        '\u2018': "'", '\u2019': "'", '\u201c': '"', '\u201d': '"',
        '\u2013': '-', '\u2014': '-', '\u2026': '...', '\u00a0': ' ',
        '\n': ' ', '\r': ' ', '\t': ' ',
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    text = text.encode('ascii', errors='ignore').decode('ascii')
    text = ' '.join(text.split())
    if len(text) > MAX_TEXT_LENGTH:
        truncated = text[:MAX_TEXT_LENGTH]
        last_period = truncated.rfind('.')
        if last_period > MAX_TEXT_LENGTH * 0.5:
            text = truncated[:last_period + 1]
        else:
            text = truncated
    return text

def query_polke(text):
    text = clean_text_for_api(text)
    params = {'text': text, 'annotate': 'true', 'tokenize': 'false'}
    response = requests.post(POLKE_URL, params=params, timeout=30)
    response.raise_for_status()
    return response.json()

def to_5band(profile):
    return {
        'A1': profile.get('A1', 0),
        'A2': profile.get('A2', 0),
        'B1': profile.get('B1', 0),
        'B2': profile.get('B2', 0),
        'C': profile.get('C1', 0) + profile.get('C2', 0),
    }

def get_grammar_profile(polke_response, egp):
    annotations = polke_response.get('annotationList', [])
    unique_cids = set(a['constructID'] for a in annotations
                      if a['constructID'] not in TIER1_FILTER)
    level_counts = Counter()
    for cid in unique_cids:
        cid_level = egp['level'].get(cid, 'Unknown')
        if cid_level in LEVEL_ORDER:
            level_counts[cid_level] += 1

    total = sum(level_counts.values())
    if total == 0:
        return None, [], 0

    profile = {l: level_counts.get(l, 0) / total * 100 for l in LEVELS}

    # Ceiling constructs
    ceilings = []
    for cid in sorted(unique_cids):
        level = egp['level'].get(cid, 'Unknown')
        if level in LEVEL_ORDER:
            ceilings.append({
                'id': cid,
                'level': level,
                'category': egp['category'].get(cid, '?'),
                'cando': egp['cando'].get(cid, '?'),
                'count': sum(1 for a in annotations if a['constructID'] == cid),
            })

    return to_5band(profile), ceilings, len(unique_cids)

def get_vocab_profile(text, nlp, evp):
    doc = nlp(text)
    level_counts = Counter()
    not_found = []
    words_by_level = defaultdict(list)
    skipped = 0

    for token in doc:
        if token.is_punct or token.is_space or token.like_num:
            continue
        word = token.text.lower().strip()
        lemma = token.lemma_.lower().strip()
        if len(word) <= 1:
            continue
        if word in FUNCTION_WORDS or lemma in FUNCTION_WORDS:
            skipped += 1
            continue

        level = evp.get(lemma) or evp.get(word)
        if level is None and word.endswith("'s"):
            level = evp.get(word[:-2])

        if level is not None:
            level_counts[level] += 1
            words_by_level[level].append(word)
        else:
            not_found.append(word)

    total_profiled = sum(level_counts.values())
    total_content = total_profiled + len(not_found)

    if total_profiled == 0:
        return None, [], 0, 0

    profile = {l: level_counts.get(l, 0) / total_profiled * 100 for l in LEVELS}
    coverage = total_profiled / total_content * 100 if total_content > 0 else 0

    # Ceiling words (unique, sorted by level desc)
    ceilings = []
    for level in ['C2', 'C1', 'B2', 'B1', 'A2']:
        unique_words = sorted(set(words_by_level.get(level, [])))
        for w in unique_words:
            ceilings.append({
                'word': w,
                'level': level,
                'count': words_by_level[level].count(w),
            })

    return to_5band(profile), ceilings, coverage, total_profiled

def classify_band(grammar_profile, vocab_profile):
    """Find nearest band using combined grammar + vocab centroids."""
    if not grammar_profile or not vocab_profile:
        return 'B1'

    g_b1p = grammar_profile['B1'] + grammar_profile['B2'] + grammar_profile['C']
    v_b1p = vocab_profile['B1'] + vocab_profile['B2'] + vocab_profile['C']

    best_band = 'B1'
    best_dist = float('inf')
    for level in ['A1', 'A2', 'B1', 'B2']:
        gb = GRAMMAR_BASELINES[level]
        vb = VOCAB_BASELINES[level]
        g_ref = gb['B1'] + gb['B2'] + gb['C']
        v_ref = vb['B1'] + vb['B2'] + vb['C']
        dist = ((g_b1p - g_ref)**2 + (v_b1p - v_ref)**2) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_band = level
    return best_band

def get_qualifier(your_b1p, target_b1p, dimension):
    diff = your_b1p - target_b1p
    abs_diff = abs(diff)
    if abs_diff < 2:
        return "✓", f"{dimension} closely matches the target level.", "green"
    if abs_diff < 6:
        degree = "slightly"
    elif abs_diff < 12:
        degree = "moderately"
    else:
        degree = "considerably"
    if diff > 0:
        return "▲", f"{dimension} is {degree} more complex than the target level.", "orange"
    else:
        return "▼", f"{dimension} is {degree} simpler than the target level.", "blue"

# ============================================================
# RENDERING FUNCTIONS
# ============================================================

def render_bar(profile, highlight=False):
    """Render a stacked bar as HTML."""
    border = "border: 2px solid #534AB7; border-radius: 6px;" if highlight else "opacity: 0.55;"
    height = "32px" if highlight else "24px"
    segments = ""
    for band in BANDS:
        pct = profile.get(band, 0)
        if pct < 0.3:
            continue
        color = BAND_COLORS[band]
        label = f"{band} {pct:.0f}%" if pct >= 5 else ""
        segments += f'<div style="width:{pct}%;background:{color};display:flex;align-items:center;justify-content:center;font-size:10px;font-weight:500;color:rgba(0,0,0,0.7);overflow:hidden;">{label}</div>'
    return f'<div style="display:flex;height:{height};border-radius:4px;overflow:hidden;{border}">{segments}</div>'

def render_comparison(grammar_profile, vocab_profile, target_level):
    """Render the full comparison view."""
    target_idx = ['A1', 'A2', 'B1', 'B2'].index(target_level)
    below_level = ['A1', 'A2', 'B1', 'B2'][max(0, target_idx - 1)] if target_idx > 0 else None

    # Grammar section
    st.markdown("**Grammar**")
    if below_level:
        col1, col2 = st.columns([1, 5])
        with col1:
            st.markdown(f'<div style="text-align:right;font-size:12px;color:gray;padding-top:4px;">Typical {below_level}</div>', unsafe_allow_html=True)
        with col2:
            st.markdown(render_bar(GRAMMAR_BASELINES[below_level]), unsafe_allow_html=True)

    col1, col2 = st.columns([1, 5])
    with col1:
        st.markdown(f'<div style="text-align:right;font-size:12px;color:#534AB7;font-weight:600;padding-top:6px;">Your text</div>', unsafe_allow_html=True)
    with col2:
        st.markdown(render_bar(grammar_profile, highlight=True), unsafe_allow_html=True)

    col1, col2 = st.columns([1, 5])
    with col1:
        st.markdown(f'<div style="text-align:right;font-size:12px;color:gray;padding-top:4px;">Typical {target_level}</div>', unsafe_allow_html=True)
    with col2:
        st.markdown(render_bar(GRAMMAR_BASELINES[target_level]), unsafe_allow_html=True)

    # Grammar qualifier
    your_g_b1p = grammar_profile['B1'] + grammar_profile['B2'] + grammar_profile['C']
    target_g_b1p = GRAMMAR_BASELINES[target_level]['B1'] + GRAMMAR_BASELINES[target_level]['B2'] + GRAMMAR_BASELINES[target_level]['C']
    icon, text, color = get_qualifier(your_g_b1p, target_g_b1p, "Grammar")
    st.markdown(f'<div style="font-size:13px;margin:4px 0 16px;"><span style="color:{color};">{icon}</span> {text}</div>', unsafe_allow_html=True)

    # Vocabulary section
    st.markdown("**Vocabulary**")
    if below_level:
        col1, col2 = st.columns([1, 5])
        with col1:
            st.markdown(f'<div style="text-align:right;font-size:12px;color:gray;padding-top:4px;">Typical {below_level}</div>', unsafe_allow_html=True)
        with col2:
            st.markdown(render_bar(VOCAB_BASELINES[below_level]), unsafe_allow_html=True)

    col1, col2 = st.columns([1, 5])
    with col1:
        st.markdown(f'<div style="text-align:right;font-size:12px;color:#534AB7;font-weight:600;padding-top:6px;">Your text</div>', unsafe_allow_html=True)
    with col2:
        st.markdown(render_bar(vocab_profile, highlight=True), unsafe_allow_html=True)

    col1, col2 = st.columns([1, 5])
    with col1:
        st.markdown(f'<div style="text-align:right;font-size:12px;color:gray;padding-top:4px;">Typical {target_level}</div>', unsafe_allow_html=True)
    with col2:
        st.markdown(render_bar(VOCAB_BASELINES[target_level]), unsafe_allow_html=True)

    # Vocabulary qualifier
    your_v_b1p = vocab_profile['B1'] + vocab_profile['B2'] + vocab_profile['C']
    target_v_b1p = VOCAB_BASELINES[target_level]['B1'] + VOCAB_BASELINES[target_level]['B2'] + VOCAB_BASELINES[target_level]['C']
    icon, text, color = get_qualifier(your_v_b1p, target_v_b1p, "Vocabulary")
    st.markdown(f'<div style="font-size:13px;margin:4px 0 0;"><span style="color:{color};">{icon}</span> {text}</div>', unsafe_allow_html=True)

def render_ceiling_flags(grammar_ceilings, vocab_ceilings, target_level):
    """Render ceiling flags for items above target level."""
    target_score = LEVEL_ORDER.get(target_level, 2)

    # Filter grammar ceilings
    gram_above = [c for c in grammar_ceilings if LEVEL_ORDER.get(c['level'], 0) > target_score]
    gram_above.sort(key=lambda x: (-LEVEL_ORDER.get(x['level'], 0), -x['count']))

    # Filter vocab ceilings
    vocab_above = [c for c in vocab_ceilings if LEVEL_ORDER.get(c['level'], 0) > target_score]
    vocab_above.sort(key=lambda x: (-LEVEL_ORDER.get(x['level'], 0), -x['count']))

    if not gram_above and not vocab_above:
        st.info("No grammar structures or vocabulary above the target level were found.")
        return

    if gram_above:
        st.markdown('<div style="font-size:12px;color:gray;font-weight:500;text-transform:uppercase;letter-spacing:0.5px;margin:8px 0 4px;">Grammar structures</div>', unsafe_allow_html=True)
        for item in gram_above[:8]:
            badge_color = "#FFF3E0" if item['level'] in ['B1'] else "#FCEBEB" if item['level'] in ['B2'] else "#EEEDFE"
            text_color = "#854F0B" if item['level'] in ['B1'] else "#993C1D" if item['level'] in ['B2'] else "#3C3489"
            cando = str(item['cando'])[:80]
            st.markdown(
                f'<div style="display:flex;align-items:baseline;gap:8px;padding:5px 0;border-bottom:0.5px solid #eee;font-size:13px;">'
                f'<span style="font-size:11px;font-weight:500;padding:2px 8px;border-radius:6px;background:{badge_color};color:{text_color};flex-shrink:0;">{item["level"]}</span>'
                f'<span><strong>{item["category"]}</strong> <span style="color:gray;">— {cando} (×{item["count"]})</span></span>'
                f'</div>', unsafe_allow_html=True
            )

    if vocab_above:
        st.markdown('<div style="font-size:12px;color:gray;font-weight:500;text-transform:uppercase;letter-spacing:0.5px;margin:12px 0 4px;">Vocabulary</div>', unsafe_allow_html=True)
        for item in vocab_above[:12]:
            badge_color = "#FFF3E0" if item['level'] in ['B1'] else "#FCEBEB" if item['level'] in ['B2'] else "#EEEDFE"
            text_color = "#854F0B" if item['level'] in ['B1'] else "#993C1D" if item['level'] in ['B2'] else "#3C3489"
            st.markdown(
                f'<div style="display:flex;align-items:baseline;gap:8px;padding:5px 0;border-bottom:0.5px solid #eee;font-size:13px;">'
                f'<span style="font-size:11px;font-weight:500;padding:2px 8px;border-radius:6px;background:{badge_color};color:{text_color};flex-shrink:0;">{item["level"]}</span>'
                f'<span><strong>{item["word"]}</strong> <span style="color:gray;">(×{item["count"]})</span></span>'
                f'</div>', unsafe_allow_html=True
            )

# ============================================================
# MAIN APP
# ============================================================

st.title("CEFR Text Profiler")
st.markdown("Analyse English text for grammar and vocabulary complexity against CEFR levels.")

text_input = st.text_area(
    "Paste your text here:",
    height=200,
    placeholder="Enter at least 50 words for meaningful results. 300+ words recommended for accuracy."
)

col1, col2 = st.columns([1, 3])
with col1:
    target_level = st.selectbox("Target level:", ['A1', 'A2', 'B1', 'B2'], index=2)
with col2:
    st.markdown("")

analyse_button = st.button("Analyse", type="primary", use_container_width=True)

if analyse_button and text_input.strip():
    word_count = len(text_input.split())

    if word_count < 20:
        st.error("Please enter at least 20 words for analysis.")
    else:
        if word_count < 300:
            st.warning(f"Text is {word_count} words. Results are more reliable with 300+ words.")

        # Load resources
        with st.spinner("Loading language models..."):
            nlp = load_spacy()
            evp = load_evp()
            egp = load_egp()

        # Grammar analysis
        with st.spinner("Analysing grammar (querying POLKE API)..."):
            try:
                polke_response = query_polke(text_input)
                grammar_profile, grammar_ceilings, unique_constructs = get_grammar_profile(polke_response, egp)
            except requests.exceptions.Timeout:
                st.error("The POLKE grammar server timed out. Please try again in a moment.")
                st.stop()
            except requests.exceptions.ConnectionError:
                st.error("Could not connect to the POLKE grammar server. Please check your internet connection.")
                st.stop()
            except Exception as e:
                st.error(f"Grammar analysis error: {e}")
                st.stop()

        # Vocabulary analysis
        with st.spinner("Analysing vocabulary..."):
            vocab_profile, vocab_ceilings, coverage, total_profiled = get_vocab_profile(text_input, nlp, evp)

        if not grammar_profile or not vocab_profile:
            st.error("Could not generate profiles. The text may be too short or contain no recognisable English.")
            st.stop()

        # Classify overall band
        overall_band = classify_band(grammar_profile, vocab_profile)

        # Grammar description
        g_b1p = grammar_profile['B1'] + grammar_profile['B2'] + grammar_profile['C']
        v_b1p = vocab_profile['B1'] + vocab_profile['B2'] + vocab_profile['C']
        if g_b1p > v_b1p + 3:
            balance = "Grammar is more complex than vocabulary."
        elif v_b1p > g_b1p + 3:
            balance = "Vocabulary is more complex than grammar."
        else:
            balance = "Grammar and vocabulary are at similar levels."

        # Display results
        st.divider()

        # Banner
        bcol1, bcol2 = st.columns([1, 5])
        with bcol1:
            st.markdown(f'<div style="font-size:48px;font-weight:500;text-align:center;padding:8px 0;">{overall_band}</div>', unsafe_allow_html=True)
        with bcol2:
            st.markdown(f"**This text operates primarily in the {overall_band} range.**")
            st.markdown(f"{balance}")

        # Metrics
        mcol1, mcol2, mcol3 = st.columns(3)
        mcol1.metric("Words", word_count)
        mcol2.metric("EVP coverage", f"{coverage:.0f}%")
        mcol3.metric("Unique constructs", unique_constructs)

        st.divider()

        # Comparison bars
        render_comparison(grammar_profile, vocab_profile, target_level)

        st.divider()

        # Ceiling flags
        st.markdown("**Ceiling flags** — items above the target that may challenge students")
        render_ceiling_flags(grammar_ceilings, vocab_ceilings, target_level)

        # Footer
        st.divider()
        st.caption(
            "Grammar analysis powered by [POLKE](https://polke.kibi.group/) (University of Tübingen). "
            "Vocabulary profiled against the [English Vocabulary Profile](https://www.englishprofile.org/wordlists/evp). "
            "Grammar constructs mapped via the [English Grammar Profile](https://www.englishprofile.org/english-grammar-profile/). "
            "This tool provides approximate guidance — language complexity cannot be fully quantified."
        )

elif analyse_button:
    st.warning("Please paste some text to analyse.")
