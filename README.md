<div align="center">

# LeanRetarget

**From a human hand–object demonstration to a dexterous robot controller.**

[![Project Page](https://img.shields.io/badge/project-page-285780)](https://lean-retarget.github.io/)
[![arXiv](https://img.shields.io/badge/arXiv-2612.40583-b31b1b)](https://arxiv.org/abs/2612.40583)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![DexRetargetBench](https://img.shields.io/badge/benchmark-DexRetargetBench-2EA44F)](https://dexretargetbench.github.io/)

</div>

> **The code will be released here soon.** Star or watch this repository to be notified.

LeanRetarget takes a task from [DexRetargetBench](https://github.com/DexRetargetBench/h2r-bench) (a human demonstration, a robot and their physics scene) and trains a controller for it in three stages:

1. **Kinematic retargeting.** Lean IK fits the robot hands to the demonstration.
2. **Action retargeting.** iLQR finds joint commands whose simulated motion follows the IK result.
3. **Interaction retargeting.** FlashSAC trains a residual policy on top of these commands to handle contact.

Results, videos and comparisons with other methods are on the [DexRetargetBench leaderboard](https://dexretargetbench.github.io/).
