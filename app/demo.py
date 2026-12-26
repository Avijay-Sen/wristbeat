"""Interactive demo. Run with `make demo`; it needs no dataset download."""

import matplotlib.pyplot as plt
import streamlit as st

from wristbeat.demo import HARD_CASE, analyze, demo_figure, load_excerpts

st.set_page_config(page_title="wristbeat", layout="centered")
st.title("Heart rate estimation from a moving wrist")
st.caption("Research prototype. Not a medical device.")

cases = load_excerpts()
title = st.selectbox("Activity", list(cases), index=list(cases).index("Walking"))
case = cases[title]
result = analyze(case)
window = st.slider("Window (a new one every 2 s)", 1, len(case.hr_bpm), len(case.hr_bpm)) - 1

estimate, reference = result.estimate[window], float(case.hr_bpm[window])
st.write(f"Subject {case.subject}")
left, middle, right, last = st.columns(4)
left.metric("Estimate", f"{estimate:.0f} bpm")
middle.metric("ECG reference", f"{reference:.0f} bpm")
right.metric("Confidence", f"{result.confidence[window]:.0%}")
last.metric("Mean error, excerpt", f"{result.mae:.1f} bpm")

fig = demo_figure(title, case, result, window)
st.pyplot(fig)
plt.close(fig)

if title == HARD_CASE:
    st.warning(
        "The method fails here: it follows a wrong rate for minutes, with high confidence. "
        "This is the worst walking result among the 10 held-out people."
    )
st.markdown(
    "The estimates are computed live by the classical method, which was tuned on other people. "
    "Except for the worst case, each excerpt is from the person with the middle error for "
    "that activity. Tracking starts fresh here, so errors differ slightly from the full results."
)
st.caption(
    "Data: excerpts of PPG-DaLiA (Reiss, Indlekofer, Schmidt and Van Laerhoven, 2019), "
    "doi.org/10.24432/C53890, CC BY 4.0. Cut into short pieces and reduced to the signals shown."
)
