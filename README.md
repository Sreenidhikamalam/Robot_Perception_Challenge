NYU ROB-GY 6203 Robot Perception (Fall 2026), Visual Navigation Challenge.
Team: Sreenidhi Kamalam Mohan Nirmal Kumar and Anabelle Brodsky.

A robot sees the maze only through a 320×240 camera. Before each run it gets the images from
three exploration drives through the same maze (with the action that led to each image) and
four photos taken at the goal (front, left, back, right). It must drive to the goal and check
in within 0.2 m and 20°, using as few steps as possible.

This repo contains two complete agents. Both use the same navigation, but recognise places
and estimate motion with different features, so their results can be compared directly.

| Agent | File | Local features | Place recognition |
|---|---|---|---|
| Approach 1 | `source/final_agent_v5.py` | RootSIFT (128-D, L2) | VLAD (64 words, PCA to 256-D) |
| Approach 2 | `source/final_agent_orb.py` | ORB (FAST + rotated BRIEF, 256-bit, Hamming) | Bag of binary words, TF-IDF (256 words, ORB-SLAM style) |

`final_agent_v3.py` is the earlier version of Approach 1, which scored 10/10 on the midterm
leaderboard. `final_agent_v5.py` only changes the goal approach (see below).

## Results

Practice Large (41×41 maze, about 27,000 exploration images), online challenge server:

| Agent | Score | Steps | SPL | Distance | Heading | Time per step |
|---|---|---|---|---|---|---|
| v3 (RootSIFT + VLAD) | 10/10 | 719 | 1.00 | 2.0 cm | 1.1° | 264 ms |
| v5 (RootSIFT + VLAD) | 10/10 | 617 | 1.00 | 0.34 cm | 0.2° | 417 ms |
| ORB + BoW, run 1 | 10/10 | 572 | 1.00 | 1.2 cm | 0.2° | 372 ms |
| ORB + BoW, run 2 | 10/10 | 748 | 1.00 | 1.4 cm | 0.7° | 187 ms |

Local mazes (local simulator, 3 motion seeds each, points out of 10):

| Agent | Maze 7 | Maze 12 | Maze 21 |
|---|---|---|---|
| v3 | 10, 10, 10 | 10, 10, 10 | 7, 7, 7 |
| v5 | 10, 10, 10 | 10, 10, 10 | 7, 7, 7 |

On maze 21 both agents reach the goal (about 1 cm, under 1°) but lose path-efficiency points:
the exploration drives never travelled one short link near the goal, so the route through
the exploration graph is a long detour.

## How it works (both agents)

1. **Range scan from one image.** In every image column, the row where the floor meets the
   wall gives the distance to that wall. The camera height is the unit of length, so no
   calibration target is needed. The floor and wall colours are learnt from the exploration
   images.
2. **Features.** Approach 1: SIFT on a 2× upsampled image, converted to RootSIFT.
   Approach 2: ORB on the same image.
3. **Odometry between exploration frames.** Features matched between consecutive frames
   (ratio test plus a cross check) go into a planar RANSAC; the yaw and translation are
   refined by aligning the two range scans.
4. **Loop closures.** Each frame's global descriptor (VLAD or bag of words) proposes candidate
   revisits. Each candidate is checked geometrically, and only loops that agree with
   each other are kept.
5. **Graph.** Exploration frames are nodes; drive steps and verified loops are edges with
   relative poses. The cost of an edge is the number of ticks it takes to drive and turn.
6. **Goal.** The four goal photos are matched to exploration frames; their relative poses
   vote for one goal pose in the graph.
7. **Localisation during the run.** The current image is matched to nearby graph frames and,
   when needed, to the best global-descriptor candidates. Each match is checked against the
   range scan and the expected heading before the robot trusts it.
8. **Route following.** Dijkstra over the graph to the goal node; the robot steers towards
   look-ahead points on the route, keeps clear of walls from the range scans, and has a
   watchdog for getting stuck. At the goal it aligns its heading and checks in.

v5 change: the shortcut "drive straight at the goal when it is close" now also checks the
walls seen at the current spot and the current scan, and is skipped when the route is much
longer than the straight line (the goal is behind a wall).

## Running

Setup follows the course kit (`uv sync`). Put your team's key and the challenge ID in `.env`:

```
VIS_NAV_API_KEY=<your key>
VIS_NAV_CHALLENGE=<challenge id>
```

Local maze (no attempt is used):

```
uv run source/final_agent_v5.py --local 7
uv run source/final_agent_orb.py --local 7
```

Batch test on local mazes (no attempt is used; logs go to `debug/`):

```
uv run source/batch_test.py --agent final_agent_v5 --seeds 7 12 21 --motion-seeds 1 2 3
uv run source/batch_test.py --agent final_agent_orb --seeds 7 12 21 --motion-seeds 1 2 3
```

Online challenge (this uses an attempt once the agent connects):

```
uv run source/final_agent_v5.py
```

The first run on a maze downloads the exploration data and preprocesses it before
connecting, so preprocessing does not use an attempt. On a laptop this takes about an hour
for about 27,000 images. The results are cached in `cache/` (`nav-…` for v3/v5, `orb-…` for
ORB), so later runs start in seconds.

## Repository layout

```
source/final_agent_v5.py    Approach 1: RootSIFT + VLAD (final agent)
source/final_agent_v3.py    Approach 1, earlier version (midterm 10/10)
source/final_agent_orb.py   Approach 2: ORB + bag of binary words
source/batch_test.py        local multi-maze test runner
```

Each agent is a single self-contained file.

## Also explored: lattice agent

We also built an agent without image features (`source/final_agent_lattice.py`). It tracks
the robot by fitting range scans to the maze's grid of wall lines, builds a map of wall
panels with their colours, and plans over grid cells. It reached the goal in all 18 runs
on our own replica simulator, but not on the real data. In the local mazes the
exploration action labels were too coarse to build the map. On Practice Large the map came
out the right size, but revisited areas were sometimes mapped twice, so the goal photos
matched several places. It is kept for reference, not for the challenge.

## Not in this repo

`.env` (API key), exploration data (`data/`) and caches (`cache/`) are not committed.

## AI tools

Claude (Anthropic) was used to help write, debug and test the code, and to draft this README.
