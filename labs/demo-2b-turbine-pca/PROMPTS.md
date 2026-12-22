## Prompts for Demo 2B

Copy one prompt at a time, run the result, check it, then send the next.

### Prompt 1: Compress

```text
Using data/turbine_sensors.csv, build a Streamlit app that standardises the sensors and runs PCA on the first 1,500 hours.
Show the correlation heatmap, the scree plot, cumulative variance, a heatmap of the eigenvectors and a 3D plot of the first three scores coloured by time.
```

### Prompt 2: Warn early

```text
Rebuild each reading from k components, plot the reconstruction error over time with a limit at the 99.5th percentile of the healthy hours, report the first sustained alarm and list the sensors with the largest error in the last 48 hours.
```

**Before you accept any code:** is the split made before anything is fitted? Which split produced the number on screen? Does the chart match the table?
