# hexpack

Search for dense packings of `n` congruent squares (free rotation) in a regular hexagon of side 1.
Goal: maximize the square side `s`. (Equivalent to minimizing hexagon size for unit squares.)

## Method
- Variables: centre, angle of each square, plus the common side `s`.
- Overlap measured by SAT penetration depth (min over the 4 separating axes); hexagon containment by
  support-function violation on the 6 edge normals. Penalty is squared; JAX gives exact gradients.
- Minimize `-s + mu * penalty` with L-BFGS, ramping `mu` 10 → 1e9 from random starts. Low `mu` lets squares
  "inflate" through each other, high `mu` hardens them into a jammed packing.
- Many random seeds in parallel; best kept in `results/n.json`.
- Reported `s` is shrunk by `2 * max violation` so it is (numerically) feasible.
- Sanity: n=1 gives 3-√3 = 1.26795, n=3 gives √3-1 = 0.73205.

## Usage
```
python3 -m venv .venv && .venv/bin/pip install numpy scipy jax matplotlib
.venv/bin/python run.py 11 --seeds 200     # search
.venv/bin/python report.py                 # rebuild this README
```

## Best results found

| n | square side s | picture |
|---|---|---|
| 1 | 1.26794919 | ![1](results/1.png) |
| 2 | 0.86602540 | ![2](results/2.png) |
| 3 | 0.73205081 | ![3](results/3.png) |
| 4 | 0.65803701 | ![4](results/4.png) |
| 5 | 0.57735027 | ![5](results/5.png) |
| 6 | 0.54887719 | ![6](results/6.png) |
| 7 | 0.53521072 | ![7](results/7.png) |
| 8 | 0.46428468 | ![8](results/8.png) |
| 9 | 0.44801848 | ![9](results/9.png) |
| 10 | 0.43301270 | ![10](results/10.png) |
| 11 | 0.41469015 | ![11](results/11.png) |
| 12 | 0.40926985 | ![12](results/12.png) |
| 13 | 0.38845062 | ![13](results/13.png) |
| 14 | 0.38148923 | ![14](results/14.png) |
| 15 | 0.36125339 | ![15](results/15.png) |
| 16 | 0.35377019 | ![16](results/16.png) |
| 17 | 0.34641016 | ![17](results/17.png) |
| 18 | 0.34209141 | ![18](results/18.png) |
| 19 | 0.33924548 | ![19](results/19.png) |
| 20 | 0.31459719 | ![20](results/20.png) |
