# Combinatorial Causal Bandits without Graph Skeleton
[![](https://tokei.rs/b1/github/fengtony686/CCB-without-Graph)](https://github.com/fengtony686/CCB-without-Graph)      
This repository contains code of numerical experiments for paper:         
**Combinatorial Causal Bandits without Graph Skeleton**  
ACML 2024  
[Shi Feng](https://fengshi.link/), [Nuoya Xiong](https://xiongny.github.io/index.html), [Wei Chen](https://www.microsoft.com/en-us/research/people/weic/)          
[[ArXiv Version](https://arxiv.org/abs/2301.13392)]

## Appendix G simulation settings

New runs use 50 repetitions and ε = 0.02 directly. The
[earlier launcher](https://github.com/fengtony686/CCB-without-Graph/blob/6474541fc24e98e111c5200f01b2ba66aea0da1c/main.py)
passed a multiplier of 1/8, giving ε = 0.0125. Both graph-learning
methods now use only identified parents when fewer than two qualify.
This avoids treating a leftover -1 placeholder as the last node.
Each algorithm has a separate random stream.

Choose a horizon with `--rounds` (10000, 20000, 40000 or 80000)
and a starting seed with `--seed` (default 0). New plots go to
`reruns/`. The archived samples in `results/` have not been regenerated.

## Usage
The model is a parallel binary linear model (BLM). Parameters of the BLM are shown as below:
<center>
    <img src="https://github.com/fengtony686/CCB-without-Graph/raw/main/results/blm.png" width="300"/>
</center>

If you want to compare regrets of BGLM-OFU-Unknown, BLM-LR-Unknown, UCB and $\epsilon$-greedy algorithms on this BLM, you need to run
```
python main.py
```
You can find our running samples in `./results/` directory.

## Contact

If you have any questions, feel free to contact us through email (shifeng-thu@outlook.com) or Github issues. Enjoy!
