# Count Me In

Counts people walking in and out of busy places from normal camera video, and checks how accurate the count is.

![demo](results/demo.gif)

## What it does

1. Finds people in each video frame with YOLO26.
2. Follows each person from frame to frame with a tracker, so every person keeps one ID.
3. Counts a person when they walk across a line: down is IN, up is OUT.
4. Compares the result with my own hand count.

Everything was run on my laptop with a GTX 1650 (4 GB).

## 1. Which model size?

I ran all five YOLO26 sizes on one crowded street photo. I counted 46 people in it by hand.

![models](results/models.png)

| Model | People found | Speed (FPS) | GPU memory | Energy per image |
|---|---|---|---|---|
| yolo26n | 27 | 35.5 | 105 MB | 1.0 J |
| yolo26s | 32 | 17.5 | 192 MB | 2.5 J |
| yolo26m | 42 | 8.2 | 358 MB | 5.9 J |
| yolo26l | 36 | 6.6 | 378 MB | 7.5 J |
| yolo26x | 38 | 3.3 | 714 MB | 14.9 J |

- The medium model found the most people. The large and extra large models were slower and found fewer.
- Some models put two boxes on one person (one on the legs), so "people found" can be too high.
- Most missed people were at the back, half hidden behind stalls.
- The GPU used 43 to 50 W with every model, so a slower model uses more energy per image.

I used yolo26m for the rest of the project.

| Small model (n) | Medium model (m) |
|---|---|
| ![n](results/yolo26n.jpg) | ![m](results/yolo26m.jpg) |

## 2. Which tracker?

A tracker sometimes loses a person and gives them a new ID. One real person then has two or three IDs, which can make them get counted twice. So on the same video, fewer IDs means fewer mistakes.

![trackers](results/compare_trackers.png)

| Tracker | IDs given out |
|---|---|
| ByteTrack (default) | 183 |
| BoT-SORT | 167 |
| ByteTrack with my settings | 126 |

My settings: `new_track_thresh: 0.4` (only start a new ID when the model is fairly sure) and `track_buffer: 90` (remember a lost person for 3 seconds instead of 1). This cut the IDs by about 30%.

## 3. Counting people crossing a line

![count](results/count.png)

The first version counted a person the moment their centre point touched the line. People standing on the line moved a little and got counted in a random direction.

So I added a dead zone around the line. A person only counts when they go from clearly above it to clearly below it, or the other way. I also average the last 5 positions so the point doesn't jump.

## 4. How accurate is it?

I counted the crossings by hand with a small tool (`hand_line.py`) that plays the video slowly with the same line.

| | Hand count 1 | Hand count 2 | Program |
|---|---|---|---|
| IN | 10 | 14 | 13 |
| OUT | 6 | 8 | 3 |
| Total | 16 | 22 | 16 |

![evaluate](results/evaluate.png)

My two hand counts were 6 apart. Counting a dense crowd by eye is hard, even slowly.

I saved a picture of every moment where the program and my count disagreed (`misses.py`). Most of them were:

- photographers standing still on the line
- people walking along the line, not across it

The program ignores those on purpose. Its real weak spot is groups of people overlapping near the edge of the frame. The detector sometimes draws one box for two people there, and the OUT count is low because of that.

## What I would try next

- A camera at an angle instead of straight down. YOLO is trained mostly on side views of people.
- A head detector instead of a full body detector for dense crowds.
- Counting over a few minutes of video with a careful frame-by-frame ground truth.
- Running yolo26n on a small device like a Jetson to see if it is fast enough in real time.

## Run it yourself

```
pip install -r requirements.txt
python detect.py      # one photo
python models.py      # compare model sizes
python track.py       # tracking
python compare.py     # compare trackers
python count.py       # count people crossing the line
python hand_line.py   # count by hand
python evaluate.py    # compare program and hand count
python misses.py      # save pictures of disagreements
python gif.py         # make the demo gif
```

Put your video at `data/people.mp4` and your photo at `data/test.jpg`.

## Data

- Test photo by Alperen Bozkurt on Pexels: https://www.pexels.com/photo/16928937/
- Test video from Pexels: https://www.pexels.com/video/39523069/

Both are free to use under the Pexels license.