## Prompts for Demo 2A

Copy one prompt at a time, run the result, check it, then send the next.

### Prompt 1: Build the app

```text
Build a Streamlit segmentation app for data/members.csv. Fill blanks with the median, standardise, and show an elbow plot and silhouette scores for k = 2 to 10.
Cluster with K-Means at the k I choose, plot the members in two principal components and show a median profile per segment.
```

### Prompt 2: Add a second method

```text
Add a hierarchical clustering tab: draw a dendrogram with a choice of linkage, cut it into k groups and report agreement with K-Means using the adjusted Rand index.
```

### Prompt 3: Find lookalikes

```text
Add a tab that takes one customer id and lists the nearest neighbours in standardised space, with their distances.
```

**Before you accept any code:** is the split made before anything is fitted? Which split produced the number on screen? Does the chart match the table?
