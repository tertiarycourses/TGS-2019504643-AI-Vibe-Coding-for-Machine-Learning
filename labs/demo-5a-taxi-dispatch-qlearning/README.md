# Demo 5A: Taxi dispatch: Q-learning and Bellman

Topic 5 · about 25 minutes

A driverless taxi must find a passenger, pick them up and drop them at the right stand with the fewest moves. Nobody gives it rules, only rewards.

## What this shows

State, action, reward, policy, value, the discount factor, exploration against exploitation, the Bellman equation, value iteration and Q-learning.

## Raw data

- [`data/random_policy_log.csv`](data/random_policy_log.csv): 2,000 moves of a driver acting at random: state, action, reward, next state. This is the kind of experience an agent learns from.

## Run it

```bash
cd labs/demo-5a-taxi-dispatch-qlearning
python3 -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run app.py
```

Your browser opens at http://localhost:8501.

## Try this

1. Tab 1: decode one grid. What earns reward?
2. Tab 2: watch reward climb from about −700 to positive.
3. Tab 3: compare the random driver with the trained table.
4. Set γ to 0.5, then 0.999. What changes in V(s)?
5. Set the exploration floor to 0.3. Why does the training curve get worse while the greedy policy stays good?

## Rebuild it yourself

[PROMPTS.md](PROMPTS.md) holds the prompts that describe this app. Use them in your AI coding assistant in an empty folder with a copy of `data/`, then compare what you get with `app.py`. Read the code before you trust a number.

All data is synthetic and built for training.
