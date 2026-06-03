# LobbyLens Evaluation Plan

The project should not claim accuracy without manually labeled test data. Use a short demo video and annotate expected visitors and events.

## Suggested Test Setup

1. Choose a 20–60 second lobby/corridor video.
2. Manually count actual unique people.
3. Mark approximate frame ranges where each person appears.
4. Run LobbyLens with fixed thresholds.
5. Compare predicted IDs with ground truth.

## Metrics

| Metric | Definition |
|---|---|
| Detection Precision | Correct visitor detections / all detections |
| Detection Recall | Correct visitor detections / actual visitors visible |
| Unique Count Error | Absolute difference between actual and predicted unique visitors |
| Duplicate IDs | Same person assigned multiple visitor IDs |
| False IDs | Non-person or wrong detection counted as visitor |
| ID Switches | Same track changes identity during a continuous appearance |
| FPS | Processed frames divided by elapsed time |

## Result Template

```text
Video: data/sample.mp4
Actual unique visitors: X
Predicted unique visitors: Y
Duplicate IDs: X
Missed visitors: X
False detections: X
Average FPS: X
Frame skip: X
Confidence threshold: X
Embedding threshold: X
```

## Threshold Experiments

Run the same video with different embedding thresholds:

- 0.35
- 0.45
- 0.55
- 0.65

Observe how duplicate IDs and false matches change.
