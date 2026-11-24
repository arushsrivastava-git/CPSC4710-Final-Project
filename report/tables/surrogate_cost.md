Training cost per surrogate, one CPU thread per fit, includes the held-out evaluation of early stopping. 'clean' = separate idle single-worker timing run; 'wall s under load' = the scoring runs, which shared the machine with other work and were slowed by up to 20x (D49), so do not quote them as cost.

| surrogate | clean s per fit (idle, 1 worker) | clean x V0 | wall s under load (NOT cost) | median wall s under load | mean epochs | fits that hit the epoch cap | params |
|---|---|---|---|---|---|---|---|
| V0 (output only) | 42.01 | 1.00 | 60.09 | 13.32 | 278.08 | 0.00 | 53633 |
| V1 (Sobolev) | 71.96 | 1.71 | 287.77 | 84.93 | 662.50 | 0.07 | 53633 |
| V2 (cosine grad) | 50.21 | 1.20 | 322.24 | 56.78 | 459.67 | 0.53 | 53633 |
| V3 (Sobolev+MMD) | 304.65 | 7.25 | 925.85 | 168.14 | 455.10 | 0.27 | 53633 |
