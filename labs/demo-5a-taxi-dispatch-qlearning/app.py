"""Demo 5A: Q-learning and the Bellman equation on Gymnasium's Taxi environment."""
from pathlib import Path
import re
import gymnasium as gym, numpy as np, pandas as pd, plotly.express as px, streamlit as st

HERE = Path(__file__).parent
ACTIONS = ["south", "north", "east", "west", "pick up", "drop off"]
ENV = "Taxi-v4"

@st.cache_resource(show_spinner="The taxi is learning...")
def train(episodes, alpha, gamma, eps_end, seed=0):
    env = gym.make(ENV); rng = np.random.default_rng(seed); Q = np.zeros((500, 6)); hist = []
    env.reset(seed=seed)
    for ep in range(episodes):
        s, _ = env.reset(); eps = max(eps_end, 1 - ep / (episodes * .6)); total, done = 0, False
        while not done:
            a = int(rng.integers(6)) if rng.random() < eps else int(Q[s].argmax())
            s2, r, term, trunc, _ = env.step(a)
            Q[s, a] += alpha * (r + gamma * (0 if term else Q[s2].max()) - Q[s, a])      # the Bellman update
            s, total, done = s2, total + r, term or trunc
        hist.append(total)
    return Q, hist

@st.cache_data
def value_iteration(gamma):
    P = gym.make(ENV).unwrapped.P; V = np.zeros(500); sweeps = []
    for _ in range(200):
        new = np.array([max(sum(p * (r + gamma * (0 if d else V[s2])) for p, s2, r, d in P[s][a]) for a in range(6)) for s in range(500)])
        sweeps.append(float(np.abs(new - V).max())); V = new
        if sweeps[-1] < 1e-6: break
    return V, sweeps

def episode(Q, seed, greedy=True):
    env = gym.make(ENV, render_mode="ansi"); s, _ = env.reset(seed=seed); rng = np.random.default_rng(seed)
    frames, total, delivered = [env.render()], 0, False
    for _ in range(60):
        a = int(Q[s].argmax()) if greedy else int(rng.integers(6))
        s, r, term, trunc, _ = env.step(a); total += r; frames.append(env.render())
        if term or trunc:
            delivered = term; break
    return frames, total, delivered

def clean(frame):
    return re.sub(r"\x1b\[[0-9;]*m", "", frame)

st.set_page_config(page_title="Demo 5A · Taxi dispatch", layout="wide")
st.title("Teach a taxi to pick up and drop off with rewards only")
c = st.sidebar
episodes = c.slider("Training episodes", 500, 8000, 4000, 500); alpha = c.slider("Learning rate α", .05, 1.0, .5, .05)
gamma = c.slider("Discount γ", .5, .999, .97); eps = c.slider("Exploration floor ε", 0.0, .3, .02, .01)
Q, hist = train(episodes, alpha, gamma, eps)
tabs = st.tabs(["1 · The world", "2 · Training", "3 · Compare", "4 · Bellman & value", "Prompts"])
with tabs[0]:
    st.code(clean(episode(Q, 1)[0][0]))
    st.write("500 states (taxi square × passenger place × destination), 6 actions. Rewards: **+20** drop-off, **−1** per move, **−10** illegal pick-up or drop-off.")
    st.dataframe(pd.read_csv(HERE / "data" / "random_policy_log.csv").head(100), width="stretch")
with tabs[1]:
    roll = pd.Series(hist).rolling(100).mean()
    st.plotly_chart(px.line(roll, labels=dict(index="episode", value="reward (100-episode mean)")), width="stretch")
with tabs[2]:
    rows = []
    for name, greedy in (("random driver", False), ("trained Q-table", True)):
        res = [episode(Q, 100 + i, greedy) for i in range(100)]
        rows.append(dict(policy=name, mean_reward=np.mean([r[1] for r in res]), delivered=np.mean([r[2] for r in res])))
    st.dataframe(pd.DataFrame(rows).set_index("policy").style.format({"mean_reward": "{:.1f}", "delivered": "{:.0%}"}))
    seed = st.number_input("Replay ride number", 0, 999, 3); frames, total, ok = episode(Q, int(seed))
    i = st.slider("Step", 0, len(frames) - 1, 0); st.code(clean(frames[i])); st.caption(f"Ride reward {total}; delivered: {ok}")
with tabs[3]:
    st.latex(r"V^*(s)=\max_a\sum_{s'}P(s'|s,a)\,[\,r+\gamma V^*(s')\,]")
    V, sweeps = value_iteration(gamma)
    st.plotly_chart(px.line(y=sweeps, log_y=True, labels=dict(x="sweep", y="largest change in V"), title="Value iteration applies Bellman until V stops moving"), width="stretch")
    grid = np.array([V[((r * 5 + col) * 5 + 0) * 4 + 1] for r in range(5) for col in range(5)]).reshape(5, 5)
    st.plotly_chart(px.imshow(grid, text_auto=".1f", color_continuous_scale="Oranges", title="V(s) for each taxi square: passenger waiting at R, going to G"), width="stretch")
    st.write("**Value-based** learning stores how good each action is, then takes the best:")
    st.dataframe(pd.DataFrame({"action": ACTIONS, "Q(s,a) learned": Q[1].round(2)}).set_index("action"))
with tabs[4]:
    st.markdown((HERE / "PROMPTS.md").read_text())
