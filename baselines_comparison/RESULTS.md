<!-- Regenerated with `python baselines_comparison/make_results_table.py --format both`.
     DT-PBO/GP-qEUBO come from experimental_results/{DT,GP}_results_head/. -->

### Final regret after 200 queries (mean ± std over seeds; lower is better)

| Function | DT-PBO | GP-qEUBO | SkewGP-HB-EI | POP-BO | MaxMinLCB | MaxMinLCB-400 |
|---|---|---|---|---|---|---|
| Branin 2D | 0.0309 ± 0.032 | 0.156 ± 0.29 | **6.68e-05 ± 7.2e-05** | 0.157 ± 0.22 | 0.533 ± 0.43 | 0.385 ± 0.29 |
| Levy 2D | 0.009 ± 0.022 | 0.00185 ± 0.0037 | **8.75e-06 ± 9.8e-06** | 0.0545 ± 0.044 | 0.28 ± 0.2 | 0.183 ± 0.24 |
| Holder 2D | **0.129 ± 0.17** | 1.84 ± 1.1 | 0.656 ± 1.1 | 1.95 ± 1.1 | 3.35 ± 2.1 | 1.14 ± 0.89 |
| De Jong N.5 2D | **3.32 ± 2.6** | 11.4 ± 2.6 | 10.5 ± 5.9 | 7.01 ± 3.5 | 30.3 ± 57 | 9.83 ± 7.2 |
| Rosenbrock 5D | 405 ± 2.6e+02 | **14.3 ± 16** | 21.9 ± 51 | 111 ± 83 | 3.97e+03 ± 2.5e+03 | 3.05e+03 ± 1.8e+03 |
| Michalewicz 5D | 1.65 ± 0.31 | **1.4 ± 0.58** | 1.78 ± 0.55 | 1.75 ± 0.34 | 2.41 ± 0.31 | 2.28 ± 0.34 |
| Schwefel 5D | **674 ± 1.5e+02** | 822 ± 1.5e+02 | 796 ± 1.7e+02 | 985 ± 1.3e+02 | 1.02e+03 ± 1.3e+02 | 995 ± 1.1e+02 |
| Hartmann 6D | 0.48 ± 0.17 | **0.0653 ± 0.087** | 0.139 ± 0.11 | 0.112 ± 0.042 | 1.27 ± 0.34 | 1.16 ± 0.35 |

### Mean wall-clock time per seed (200 queries)

| Function | DT-PBO | GP-qEUBO | SkewGP-HB-EI | POP-BO | MaxMinLCB | MaxMinLCB-400 |
|---|---|---|---|---|---|---|
| Branin 2D | 3.3s | 8.9m | 19.9m | 3.50h | 10.2s | 1.7m |
| Levy 2D | 4.3s | 10.4m | 22.4m | 3.56h | 10.1s | 1.7m |
| Holder 2D | 2.9s | 3.7m | 20.9m | 3.61h | 10.4s | 1.7m |
| De Jong N.5 2D | 4.1s | 7.5m | 18.2m | 3.43h | 10.5s | 1.7m |
| Rosenbrock 5D | 10.8s | 10.9m | 41.0m | 1.94h | 29.4s | 1.7m |
| Michalewicz 5D | 11.7s | 12.3m | 47.8m | 2.02h | 30.0s | 1.7m |
| Schwefel 5D | 9.9s | 10.5m | 34.8m | 1.83h | 29.5s | 1.7m |
| Hartmann 6D | 14.4s | 12.5m | 1.21h | 2.36h | 29.7s | 1.7m |

Seeds per cell: Branin 2D={20}, Levy 2D={20}, Holder 2D={20}, De Jong N.5 2D={20}, Rosenbrock 5D={20}, Michalewicz 5D={20}, Schwefel 5D={20}, Hartmann 6D={20}

\begin{tabular}{lcccccc}
\toprule
Function & DT-PBO & GP-qEUBO & SkewGP-HB-EI & POP-BO & MaxMinLCB & MaxMinLCB-400 \\
\midrule
Branin 2D & $0.0309 \pm 0.032$ & $0.156 \pm 0.29$ & $\mathbf{6.68 \times 10^{-5} \pm 7.2 \times 10^{-5}}$ & $0.157 \pm 0.22$ & $0.533 \pm 0.43$ & $0.385 \pm 0.29$ \\
Levy 2D & $0.009 \pm 0.022$ & $0.00185 \pm 0.0037$ & $\mathbf{8.75 \times 10^{-6} \pm 9.8 \times 10^{-6}}$ & $0.0545 \pm 0.044$ & $0.28 \pm 0.2$ & $0.183 \pm 0.24$ \\
Holder 2D & $\mathbf{0.129 \pm 0.17}$ & $1.84 \pm 1.1$ & $0.656 \pm 1.1$ & $1.95 \pm 1.1$ & $3.35 \pm 2.1$ & $1.14 \pm 0.89$ \\
De Jong N.5 2D & $\mathbf{3.32 \pm 2.6}$ & $11.4 \pm 2.6$ & $10.5 \pm 5.9$ & $7.01 \pm 3.5$ & $30.3 \pm 57$ & $9.83 \pm 7.2$ \\
Rosenbrock 5D & $405 \pm 2.6 \times 10^{2}$ & $\mathbf{14.3 \pm 16}$ & $21.9 \pm 51$ & $111 \pm 83$ & $3.97 \times 10^{3} \pm 2.5 \times 10^{3}$ & $3.05 \times 10^{3} \pm 1.8 \times 10^{3}$ \\
Michalewicz 5D & $1.65 \pm 0.31$ & $\mathbf{1.4 \pm 0.58}$ & $1.78 \pm 0.55$ & $1.75 \pm 0.34$ & $2.41 \pm 0.31$ & $2.28 \pm 0.34$ \\
Schwefel 5D & $\mathbf{674 \pm 1.5 \times 10^{2}}$ & $822 \pm 1.5 \times 10^{2}$ & $796 \pm 1.7 \times 10^{2}$ & $985 \pm 1.3 \times 10^{2}$ & $1.02 \times 10^{3} \pm 1.3 \times 10^{2}$ & $995 \pm 1.1 \times 10^{2}$ \\
Hartmann 6D & $0.48 \pm 0.17$ & $\mathbf{0.0653 \pm 0.087}$ & $0.139 \pm 0.11$ & $0.112 \pm 0.042$ & $1.27 \pm 0.34$ & $1.16 \pm 0.35$ \\
\bottomrule
\end{tabular}
| Function | Arms | Discretization floor | MaxMinLCB final regret | Algorithmic gap | Floor as % of regret |
|---|---|---|---|---|---|
| Branin 2D | 100 | 0.528 | 0.533 | 0.00566 | 99% |
| Levy 2D | 100 | 0.276 | 0.28 | 0.00393 | 99% |
| Holder 2D | 100 | 3.35 | 3.35 | 0 | 100% |
| De Jong N.5 2D | 100 | 29.6 | 30.3 | 0.696 | 98% |
| Rosenbrock 5D | 200 | 2.45e+03 | 3.97e+03 | 1.51e+03 | 62% |
| Michalewicz 5D | 200 | 2.28 | 2.41 | 0.126 | 95% |
| Schwefel 5D | 200 | 966 | 1.02e+03 | 53.5 | 95% |
| Hartmann 6D | 200 | 1.2 | 1.27 | 0.0688 | 95% |

| Function | Arms | Discretization floor | MaxMinLCB final regret | Algorithmic gap | Floor as % of regret |
|---|---|---|---|---|---|
| Branin 2D | 400 | 0.156 | 0.385 | 0.229 | 41% |
| Levy 2D | 400 | 0.1 | 0.183 | 0.0826 | 55% |
| Holder 2D | 400 | 0.621 | 1.14 | 0.514 | 55% |
| De Jong N.5 2D | 400 | 6.36 | 9.83 | 3.46 | 65% |
| Rosenbrock 5D | 400 | 1.36e+03 | 3.05e+03 | 1.69e+03 | 45% |
| Michalewicz 5D | 400 | 2.09 | 2.28 | 0.194 | 91% |
| Schwefel 5D | 400 | 882 | 995 | 112 | 89% |
| Hartmann 6D | 400 | 0.921 | 1.16 | 0.239 | 79% |
