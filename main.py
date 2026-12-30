import matplotlib.pyplot as plt
import numpy as np
from tqdm import trange
from utils.parallel_graph import ParallelGraph
from utils.ucb import run_ucb
from utils.epsilon_greedy import run_eps_greedy
from utils.blm_lr import run_blm_lr_unknown
from utils.blm_ofu import run_blm_ofu_unknown
import seaborn as sns
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

EPSILON = 0.02
REPEATS = 50


def compute_regret_list(graph, algorithm, kwargs, seed):
    np.random.seed(seed)
    rounds = np.arange(0, graph.T + 1, 100)
    best_y = graph.best_expect_y()
    regrets = np.empty((REPEATS, len(rounds)))
    for i in trange(REPEATS):
        payoff, _ = algorithm(graph, **kwargs)
        if np.shape(payoff) != rounds.shape:
            raise ValueError("Expected cumulative payoffs at 100-round intervals including zero")
        regrets[i] = best_y * rounds - np.asarray(payoff)
    return regrets.mean(axis=0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, choices=[10000, 20000, 40000, 80000], default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    graph = ParallelGraph([.3, .3, .2, .2, .2], [.3, .3, .13, .13, .13], args.rounds, 2)
    methods = [
        ("BGLM-OFU-Unknown", run_blm_ofu_unknown, {}, "+"),
        ("BLM-LR-Unknown", run_blm_lr_unknown, {}, "x"),
        ("Standard UCB", run_ucb, {}, "o"),
        (f"ε-Greedy (ε={EPSILON})", run_eps_greedy, {"epsilon": EPSILON}, "D"),
    ]
    seeds = np.random.SeedSequence(args.seed).spawn(len(methods))
    rounds = np.arange(0, args.rounds + 1, 100)
    fig, ax = plt.subplots(figsize=(5.2, 3.7))
    with ProcessPoolExecutor(max_workers=len(methods)) as pool:
        jobs = [pool.submit(compute_regret_list, graph, fn, kwargs, seed.generate_state(4))
                for (_, fn, kwargs, _), seed in zip(methods, seeds)]
        for (label, _, _, marker), job, color in zip(methods, jobs, sns.color_palette("husl", 7)):
            ax.plot(rounds, job.result(), marker=marker, markevery=args.rounds // 500,
                    color=color, label=label)
    ax.set(xlabel="Round Number", ylabel="Cumulative Regret")
    ax.legend()
    fig.tight_layout()
    output = Path("reruns")
    output.mkdir(exist_ok=True)
    fig.savefig(output / f"{args.rounds}-seed-{args.seed}.png")
    plt.show()


if __name__ == "__main__":
    main()
