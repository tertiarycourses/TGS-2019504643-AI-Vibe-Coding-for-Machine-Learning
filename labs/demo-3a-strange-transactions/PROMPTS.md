## Prompts for Demo 3A

Copy one prompt at a time, run the result, check it, then send the next.

### Prompt 1: Build the queue

```text
Using data/card_stream.csv only, build a Streamlit app that engineers features (log amount, log distance, log time gap, payments in last hour, night flag, online) and scores every payment with a z-score rule, Isolation Forest, Local Outlier Factor and One-Class SVM.
Let me set an alert budget and show the ranked review queue with a plain-English reason for each row. Never call a row fraud.
```

### Prompt 2: Score the detectors

```text
Add a tab that reads data/investigator_findings.csv and compares the detectors by precision, recall and recall per fraud pattern at my alert budget.
```

**Before you accept any code:** is the split made before anything is fitted? Which split produced the number on screen? Does the chart match the table?
