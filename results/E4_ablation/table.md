
| planner | setting | n | success | cw angle (deg) | drop rate | mean time to drop (s) | speed error (rad/s) | angle tracking RMSE (deg) | control rate (rad/s) | plan time (s) | real-time factor |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MPPI | variant=full | 5 | 100% | 473 ± 49 | 0% | nan | 0.783 | 47.6 | 2.81 | 0.088 | 2.2x |
| MPPI | variant=velocity_cost | 5 | 0% | 38 ± 30 | 0% | nan | 0.522 | 299.4 | 2.39 | 0.076 | 1.9x |
| MPPI | variant=contact_3 | 5 | 100% | 474 ± 61 | 0% | nan | 0.823 | 52.2 | 2.85 | 0.083 | 2.1x |
| MPPI | variant=weak_home | 5 | 80% | 460 ± 83 | 0% | nan | 0.757 | 54.0 | 2.80 | 0.076 | 1.9x |
| MPPI | variant=no_contact | 5 | 100% | 452 ± 50 | 0% | nan | 0.777 | 58.9 | 2.74 | 0.077 | 1.9x |
