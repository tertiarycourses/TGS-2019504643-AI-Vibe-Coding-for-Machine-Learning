# Demo 5B: CartPole: Q-learning against PPO

Topic 5 · about 20 minutes

Balance a pole on a moving cart. The same task, solved two ways: estimate the value of actions, or adjust the policy directly.

## What this shows

Value-based against policy-based learning, discretising a continuous state, temporal-difference error, PPO's clipped update.

## Raw data

- [`data/random_policy_log.csv`](data/random_policy_log.csv): 2,000 steps of random pushes: cart and pole state, action, reward.

## Run it

```bash
cd labs/demo-5b-cartpole-q-vs-ppo
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at http://localhost:8501.

## Try this

1. Press 'Train both agents'. Compare the two learning curves.
2. Watch random, Q-learning and PPO balance the pole.
3. Set PPO clip to 10 (no clipping) and retrain. Is learning still steady?
4. Halve the Q-learning episodes. Which method needed more experience?

## Rebuild it yourself

[PROMPTS.md](PROMPTS.md) holds the prompts that describe this app. Use them in your AI coding assistant in an empty folder with a copy of `data/`, then compare what you get with `app.py`. Read the code before you trust a number.

All data is synthetic and built for training.
