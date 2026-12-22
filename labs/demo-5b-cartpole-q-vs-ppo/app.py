"""Demo 5B: value-based Q-learning vs policy-based PPO on Gymnasium CartPole-v1."""
from pathlib import Path
import numpy as np, pandas as pd, plotly.express as px, plotly.graph_objects as go, streamlit as st
import rl

HERE = Path(__file__).parent

@st.cache_resource(show_spinner="Training Q-learning...")
def q(episodes):
    return rl.q_learning(episodes)

@st.cache_resource(show_spinner="Training PPO...")
def p(iterations, clip):
    return rl.ppo(iterations, clip=clip)

def animate(states):
    def draw(s):
        x, th = s[0], s[2]
        return [go.Scatter(x=[x - .25, x + .25], y=[0, 0], mode="lines", line=dict(width=26, color="#3A7D7B")),
                go.Scatter(x=[x, x + np.sin(th)], y=[.08, .08 + np.cos(th)], mode="lines", line=dict(width=8, color="#D97757"))]
    frames = [go.Frame(data=draw(s)) for s in states[::4]]
    fig = go.Figure(data=draw(states[0]), frames=frames)
    fig.update_layout(showlegend=False, xaxis_range=[-2.6, 2.6], yaxis_range=[-.3, 1.3], height=380,
                      updatemenus=[dict(type="buttons", buttons=[dict(label="▶ Play", method="animate", args=[None, dict(frame=dict(duration=60, redraw=False), fromcurrent=True)])])])
    return fig

def random_agent():
    rng = np.random.default_rng(0)
    return lambda s: int(rng.integers(2))

st.set_page_config(page_title="Demo 5B · CartPole", layout="wide")
st.title("Balance the pole: learn values, or learn the policy?")
episodes = st.sidebar.slider("Q-learning episodes", 500, 5000, 2500, 500)
iters = st.sidebar.slider("PPO iterations (2,000 steps each)", 10, 80, 40, 5)
clip = st.sidebar.select_slider("PPO clip", [0.05, 0.1, 0.2, 0.4, 10.0], 0.2, help="10 = effectively no clipping")
tabs = st.tabs(["1 · The task", "2 · Learning curves", "3 · Compare & watch", "Prompts"])
with tabs[0]:
    st.write("State: cart position, cart speed, pole angle, pole speed. Actions: push left or right. Reward: **+1** for every step the pole stays up (500 = perfect).")
    st.dataframe(pd.read_csv(HERE / "data" / "random_policy_log.csv").head(100), width="stretch")
with tabs[3]:
    st.markdown((HERE / "PROMPTS.md").read_text())
if st.sidebar.button("Train both agents", type="primary") or st.session_state.get("trained"):
    st.session_state.trained = True
    qp, qh = q(episodes); pp, ph = p(iters, clip)
    with tabs[1]:
        a, b = st.columns(2)
        a.plotly_chart(px.line(pd.Series(qh).rolling(100).mean(), title="Q-learning: steps survived per episode (100-episode mean)"), width="stretch")
        b.plotly_chart(px.line(y=ph, title="PPO: mean steps survived per iteration", markers=True), width="stretch")
    with tabs[2]:
        res = []
        for name, pol in (("Random", random_agent()), ("Q-learning", qp), ("PPO", pp)):
            lens = [len(rl.play(pol, seed=500 + i)) - 1 for i in range(30)]
            res.append(dict(agent=name, mean_steps=np.mean(lens), worst=min(lens), best=max(lens)))
        st.dataframe(pd.DataFrame(res).set_index("agent").style.format("{:.0f}"))
        who = st.radio("Watch", ["Q-learning", "PPO", "Random"], horizontal=True)
        st.plotly_chart(animate(rl.play({"Q-learning": qp, "PPO": pp, "Random": random_agent()}[who], seed=501)), width="stretch")
else:
    with tabs[1]:
        st.info("Press 'Train both agents' in the sidebar.")
