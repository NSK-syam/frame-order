# Notes

## What it does (`order.py`)

1. **Thumbnails.** Each frame is shrunk (box filter) to 64 px on its long side, plus a
   sharper copy at up to 160 px.
2. **Distances.** Mean absolute pixel difference between every pair of thumbnails.
3. **Pans and scrolls.** For each frame's 10 nearest frames, the sharper copies are
   compared again with the other frame shifted one pixel in each of 8 directions. A shifted
   match costs `(1 + |dx| + |dy|)` times its difference and can only lower a distance. Without
   the penalty, frame t and frame t+2 of a slow pan look like neighbours, so real footage got
   worse; with it, nothing regressed and a 1-row-per-frame scroll went from 5% to 100%.
4. **Order.** The shortest path through all frames: greedy edges (cheapest first, no
   frame gets more than two neighbours, no loops), then 2-opt and or-opt restricted to each
   frame's 10 nearest neighbours.
5. **Direction: not decided.** The path comes out forwards or backwards arbitrarily.

## How I tested it

I had no scored videos, so I shuffled my own: 6 Xiph test sequences (foreman, bus,
coastguard, football, stefan, mobile), H.264-decoded versions, a clip with a scene cut,
ffmpeg synthetic sources (zoom, game of life, test pattern, a scrolling cellular automaton),
two short ads, and the `digits` example. That makes 15 clips of 5 to 300 frames. A further
2210-frame clip joins 8 sequences through H.264.

| | neighbours right (either way) | right and forwards | Kendall tau |
|---|---|---|---|
| starter (`order.js`, reversed names) | 0.06 | 0.02 | -0.09 |
| path, 64 px only | 0.929 | 0.47 | 0.00 |
| **path + shift-tolerant re-check (this)** | **0.993** | 0.53 | +0.07 |

The 2210-frame clip scores 0.985 on neighbours. Runtimes: 13–17 s on the host,
under 2 s per 300-frame clip in Docker, and 2–8 s for 300 frames at 1920×1080. The time
grows with frames² (all-pairs distances).

## What I tried for direction, and why it is off

A distance is the same in both directions, so the path alone cannot tell forwards from
backwards. I measured candidate "arrow of time" cues on 88 in-order clips, then on 50
windows from 10 *different* videos that played no part in choosing a cue:

- Sharpness trends and skew, saturation and brightness trends, zoom (flow divergence):
  near or below chance on the held-out set. A 3-feature vote scored 0.73 on the data it was
  chosen on and 0.56 held-out, which is selection bias.
- Skew of the changes in frame-to-frame motion: the best cue, 0.62 then 0.58–0.60 held-out.
  That is not significant (p≈0.1).

I also tried splitting the path at scene cuts and pointing each shot by that cue. A second
AI agent reviewed it and showed the split misfired on correct paths: a false "cut" one
frame into `life`, and a correct two-shot clip turned into `89..0, 90..179`. Overall
forward-neighbours dropped from 0.53 to 0.43, so it was removed.

## Where it still goes wrong

- **Direction** is a coin flip (8 of 15 test clips came out forwards, 7 reversed).
- **Scene cuts:** the order of separate shots, and each shot's direction, is arbitrary.
  Neighbours inside a shot are still right.
- **Identical frames** (holds, static shots, duplicated frames) cannot be ordered among
  themselves. Long holds in motion graphics also let the path splice shots wrongly
  (`ad` 0.96, `montage` 0.95).
- **Fast motion / low frame rate:** when consecutive frames differ more than frames
  further apart, the path can skip around (`football` 0.99, `foreman264` 0.99).
- **Very long videos:** memory and time grow with frames². About 2 GB of memory at 2200
  frames, about 3 GB and a minute at 5000.

## Run

```
docker build -t frame-order .
docker run --rm --network none -v /path/to/video/:/frames:ro frame-order
python3 test_order.py   # digits example + a synthetic scrolling clip
```
