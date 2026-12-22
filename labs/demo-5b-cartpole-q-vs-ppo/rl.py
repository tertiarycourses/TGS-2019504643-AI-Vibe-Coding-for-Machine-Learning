"""CartPole agents in plain NumPy: tabular Q-learning (value-based) and PPO (policy optimisation)."""
import gymnasium as gym
import numpy as np

# ---------------------------------------------------------------- Q-learning on a bucketed state
LOW = np.array([-2.4, -3.0, -0.21, -3.0]); HIGH = -LOW
BINS = np.array([3, 4, 10, 10])

def bucket(s):
    return tuple(np.clip(((s - LOW) / (HIGH - LOW) * BINS).astype(int), 0, BINS - 1))

def q_learning(episodes=2500, alpha=0.15, gamma=0.99, seed=0):
    env = gym.make("CartPole-v1"); rng = np.random.default_rng(seed); Q = np.zeros(tuple(BINS) + (2,)); hist = []
    env.reset(seed=seed)
    for ep in range(episodes):
        s, _ = env.reset(); b = bucket(s); done = False; steps = 0; eps = max(0.01, 1 - ep / (episodes * 0.5))
        while not done:
            a = int(rng.integers(2)) if rng.random() < eps else int(Q[b].argmax())
            s, r, term, trunc, _ = env.step(a); b2 = bucket(s)
            Q[b + (a,)] += alpha * (r + gamma * (0 if term else Q[b2].max()) - Q[b + (a,)])
            b, done, steps = b2, term or trunc, steps + 1
        hist.append(steps)
    return (lambda s: int(Q[bucket(s)].argmax())), hist

# ---------------------------------------------------------------- PPO with a linear policy and value function
SCALE = np.array([1.0, 1.0, 0.1, 1.0])

def feats(s):
    x = np.atleast_2d(s) / SCALE
    return np.hstack([x, x ** 2, x[:, [2]] * x[:, [3]], x[:, [0]] * x[:, [1]], np.ones((len(x), 1))])

def probs(theta, F):
    return 1 / (1 + np.exp(-np.clip(F @ theta, -30, 30)))     # P(push right)

def ppo(iterations=60, batch=2000, clip=0.2, lr=0.03, gamma=0.99, lam=0.95, seed=0):
    env = gym.make("CartPole-v1"); rng = np.random.default_rng(seed); n = feats(np.zeros(4)).shape[1]
    theta, w, hist = np.zeros(n), np.zeros(n), []
    env.reset(seed=seed)
    m, v, t = np.zeros(n), np.zeros(n), 0
    for _ in range(iterations):
        S, A, R, D, T, NS, lengths, length = [], [], [], [], [], [], [], 0
        s, _ = env.reset()
        for _ in range(batch):
            a = int(rng.random() < probs(theta, feats(s))[0])
            s2, r, term, trunc, _ = env.step(a); length += 1
            S.append(s); A.append(a); R.append(r / 100); T.append(term); D.append(term or trunc); NS.append(s2)
            s = s2
            if term or trunc:
                lengths.append(length); length = 0; s, _ = env.reset()
        F, FN, A, R = feats(np.array(S)), feats(np.array(NS)), np.array(A), np.array(R)
        V, VN = F @ w, FN @ w
        delta = R + gamma * VN * (1 - np.array(T)) - V                     # temporal-difference error (Bellman)
        adv = np.zeros(batch); g = 0
        for i in range(batch - 1, -1, -1):
            g = delta[i] + gamma * lam * (0 if D[i] else 1) * g; adv[i] = g
        w = np.linalg.solve(F.T @ F + 1e-3 * np.eye(n), F.T @ (adv + V))   # fit the critic
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        old = np.where(A == 1, probs(theta, F), 1 - probs(theta, F))
        for _ in range(12):
            p = probs(theta, F); pa = np.where(A == 1, p, 1 - p); ratio = pa / old
            live = ~(((ratio > 1 + clip) & (adv > 0)) | ((ratio < 1 - clip) & (adv < 0)))     # PPO's clip: ignore moves already big enough
            grad = F.T @ (live * adv * ratio * (A - p)) / batch
            t += 1; m = 0.9 * m + 0.1 * grad; v = 0.999 * v + 0.001 * grad ** 2
            theta += lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        hist.append(float(np.mean(lengths)) if lengths else float(batch))
    return (lambda s: int(probs(theta, feats(s))[0] > 0.5)), hist

def play(policy, seed=0, limit=500):
    env = gym.make("CartPole-v1"); s, _ = env.reset(seed=seed); states = [s]
    for _ in range(limit):
        s, r, term, trunc, _ = env.step(policy(s)); states.append(s)
        if term or trunc:
            break
    return np.array(states)
