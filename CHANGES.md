# Pose Tracker — Changes Overview

## What Was Added

### Video Clip Arguments (`--start` / `--end`)
Run the tracker on a specific time range instead of the full video.
```
python3 pose_tracker.py --video midflight.mp4 --start 10:24 --end 19:40
```
Accepts `MM:SS` or plain seconds. The `--start` seek is handled by OpenCV so it jumps directly without decoding earlier frames.

---

### Video Timestamp in Log (`VTS=`)
Every line in `pose_metrics.txt` now includes the video position so log entries can be cross-referenced directly against the footage.
```
2026-05-28 20:52:42, VTS=11:13.07, ID=4, HAV=0.00, HMF=0.00, WB_NO=0.000, TOTAL=0
```

---

### Two-Pool Tracking (Active + Lost)
Previously, a track deleted after 1 second of non-detection. The person would come back and get a brand new ID, losing all their history.

Now:
- **Active pool** — tracks currently visible, matched by nose position each frame.
- **Lost pool** — tracks not seen recently are moved here instead of deleted. They stay available for re-association for up to 10 minutes (`LOST_TTL_S = 600`).
- When a lost track is re-associated, its ID and event history are restored. Kinematic state (velocity, angles) resets so there is no spike from the gap.

`TRACK_TTL_S` raised from 1 s → 4 s so brief occlusions never even reach the lost pool.

---

### Camera Cut Detection
The video has frequent camera cuts. On a cut, every person's position jumps — position-only matching would silently fail and create new IDs.

Each frame now computes the mean absolute pixel difference vs the previous frame. When it exceeds `CUT_DIFF_THRESHOLD = 25`, a cut is flagged and all active tracks are immediately flushed to the lost pool so appearance matching fires instead of position matching.

---

### Appearance-Based Re-identification
After a gap or cut, position alone cannot tell who is who. Each `PersonState` now stores a **full-body HSV colour histogram** (bounding box of all visible landmarks, including face and hair).

- Built up over the first 15 frames (`APPEARANCE_MIN_FRAMES`).
- Updated slowly at 2% per frame after that to prevent wrong associations from corrupting the signature.
- **Matching for established tracks** (`>= 15 frames`): appearance dominates with weight 5×, position is a 0.2× tiebreaker. A nearby wrong person cannot beat the correct person on appearance alone.
- **Matching for new tracks** (< 15 frames): falls back to position only.

---

### Optimal Assignment (No More Greedy Swaps)
The old lost-track matching was greedy — it processed detections one at a time, so detection A could steal the wrong track and leave detection B with no valid match, causing a permanent ID swap.

Now a cost matrix is built for all unmatched detections × all lost tracks and every possible pairing is evaluated (brute-force, max 4! = 24 checks for 4 people). The globally cheapest assignment is chosen, eliminating the greedy swap.

---

## Key Constants to Tune

| Constant | Default | What it controls |
|---|---|---|
| `TRACK_TTL_S` | 4.0 s | How long before an unseen active track moves to the lost pool |
| `LOST_TTL_S` | 600.0 s | How long a lost track stays available before being permanently retired |
| `MAX_TRACK_DISTANCE` | 0.12 | Max normalised nose-position distance for active matching |
| `MAX_LOST_DISTANCE` | 0.20 | Max normalised distance for lost-pool position matching |
| `APPEARANCE_THRESHOLD` | 0.45 | Max Bhattacharyya distance to accept an appearance match |
| `APPEARANCE_MIN_FRAMES` | 15 | Frames needed before appearance is trusted for matching |
| `CUT_DIFF_THRESHOLD` | 25.0 | Mean pixel diff that triggers a camera cut flush |
