"""
Home.py
-----------
Home page of the World Cup 2026 Forecaster. This is the entry point
Streamlit runs — the pages/ directory supplies the other tabs
automatically via the sidebar.

The tournament is now fully complete — every match, including the Final,
is a real result. This page reflects that: no more live odds or
"upcoming match" framing, just the actual outcome.
"""

import streamlit as st
from src.theme import inject_css, load_results, flag, COLORS, render_bottom_nav, render_footer
from src.bracket_data import build_full_bracket


def flat(html: str) -> str:
    """
    Strip indentation and drop blank lines before handing HTML to st.markdown.
    Streamlit's markdown parser ends an HTML block at the first blank line,
    and treats any 4-space-indented text after it as a code block - which is
    how the Argentina side of the Final card turned into raw visible markup.
    """
    return "\n".join(line.strip() for line in html.splitlines() if line.strip())

st.set_page_config(
    page_title="WC26 Forecaster",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="collapsed",
)
inject_css()
render_bottom_nav("home")

df = load_results()
bracket = build_full_bracket()
final_match = bracket["Final"][0]

champion  = final_match.get("winner")
t1, t2    = final_match.get("t1"), final_match.get("t2")
runner_up = t2 if champion == t1 else t1
score     = final_match.get("score")

# ---------------------------------------------------------------------------
# Hero
# ---------------------------------------------------------------------------
st.markdown('<div class="wc-eyebrow">🏆 Final — Full Time</div>', unsafe_allow_html=True)
st.markdown(f"## {champion} are the 2026 World Cup Champions")
st.markdown(
    '<p class="wc-muted">The tournament is complete. Every one of the 103 real matches — group '
    "stage through the Final — is now a matter of record, not a forecast. This dashboard tracked "
    "it live the whole way, locking in each result as it happened and simulating only what was "
    "still genuinely uncertain.</p>",
    unsafe_allow_html=True,
)
st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# The Final result card
# ---------------------------------------------------------------------------
s1, s2 = score if score else ("–", "–")

st.markdown("#### The Final — July 19, MetLife Stadium")
st.markdown(
    flat(f"""
    <div class="wc-card">
        <div class="wc-muted" style="font-size:11px; font-weight:700; letter-spacing:1.5px;
             text-transform:uppercase; margin-bottom:16px;">
            FIFA World Cup Final · East Rutherford, New Jersey
        </div>
        <div style="display:flex; justify-content:space-between; align-items:center;">
            <div style="display:flex; align-items:center; gap:14px; width:42%;">
                <span style="font-size:42px;">{flag(t1)}</span>
                <div>
                    <div style="font-weight:{'800' if champion == t1 else '600'}; font-size:18px;
                         color:{COLORS['gold'] if champion == t1 else COLORS['text']};">{t1}</div>
                    {'<div class="wc-pill" style="font-size:10px; padding:3px 10px; margin-top:4px;">🏆 CHAMPION</div>' if champion == t1 else ''}
                </div>
            </div>
            <div style="text-align:center;">
                <div style="font-size:36px; font-weight:800; letter-spacing:2px;">{s1} – {s2}</div>
                <div class="wc-muted" style="font-size:11px; margin-top:4px;">Full Time (AET)</div>
            </div>
            <div style="display:flex; align-items:center; gap:14px; width:42%; justify-content:flex-end; text-align:right;">
                <div>
                    <div style="font-weight:{'800' if champion == t2 else '600'}; font-size:18px;
                         color:{COLORS['gold'] if champion == t2 else COLORS['text']};">{t2}</div>
                    {'<div class="wc-pill" style="font-size:10px; padding:3px 10px; margin-top:4px;">🏆 CHAMPION</div>' if champion == t2 else ''}
                </div>
                <span style="font-size:42px;">{flag(t2)}</span>
            </div>
        </div>
    </div>
    """),
    unsafe_allow_html=True,
)
st.markdown("<br>", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Tournament summary
# ---------------------------------------------------------------------------
st.markdown("#### Tournament Summary")
cols = st.columns(4)
stats = [
    ("48", "Teams"),
    ("12", "Groups"),
    ("103", "Matches Played"),
    ("39", "Days — Jun 11 to Jul 19"),
]
for col, (val, label) in zip(cols, stats):
    with col:
        st.markdown(
            flat(f"""
            <div class="wc-card" style="text-align:center; padding:20px 12px;">
                <div style="font-size:28px; font-weight:800; color:{COLORS['gold']};">{val}</div>
                <div class="wc-muted" style="font-size:11px; text-transform:uppercase;
                     letter-spacing:1px; margin-top:4px;">{label}</div>
            </div>
            """),
            unsafe_allow_html=True,
        )

st.markdown("<br>", unsafe_allow_html=True)
st.markdown(
    '<p class="wc-muted">See <b>All Teams</b> for how every one of the 48 teams\' tournament played out, '
    "<b>Groups</b> for the final group-stage standings, or "
    "<b>Path to the Final</b> for the complete real bracket, round by round.</p>",
    unsafe_allow_html=True,
)

render_footer()
