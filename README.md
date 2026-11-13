# Dynamic Pneumatic Rejector and Belt Speed Synchronization on High-Speed Conveyor Lines: A Tabular Q-Learning Approach

**[Ahmet Faruk EKEN]** · [Deep Reinforcement Learning], [Bursa Technical University] · [November 2026]

---

## Abstract

On bottling and packaging lines with variable throughput, fluctuations in conveyor speed cause a pneumatic rejector to fire too early or too late, so that defective products are missed or good products are discarded. This project formulates the problem as a Markov decision process (MDP) and trains a tabular Q-learning agent, without any neural network, to jointly adjust a discrete belt-speed command and the trigger delay of the rejector. The state (belt speed, distance of the nearest defective item to the rejector, valve readiness) and the two action dimensions are discretized into 50 states and 12 actions, yielding a 600-cell Q-table. In a custom simulation, the learned greedy policy rejected on average 11.0 defective items per 10-second episode, compared with 8.8 for a fixed-delay controller and 3.5 for a random policy, while missing 7.7, 8.0 and 13.2 defective items, respectively. No good product was discarded by the learned or the fixed policy (the random policy discarded 0.7 on average). All figures are means over 100 evaluation episodes of a single training run. We also report limitations: the delay policy converged only partially at low belt speeds, results were sensitive to the learning-rate schedule, and the simulator assumes a perfect camera and sensor.

**Keywords:** reinforcement learning, Q-learning, conveyor systems, pneumatic rejector, Markov decision process, state discretization, industrial control

---

## 1. Introduction

In high-speed filling and packaging lines, a camera inspects each product, and defective items are ejected downstream by a pneumatic pusher (rejector). The rejector can only remove an item that is inside a narrow spatial window in front of it. The time an item needs to travel from the trigger sensor to the rejector depends on the instantaneous belt speed, which fluctuates because of load changes, mechanical friction, electrical disturbances and irregular upstream flow. A fixed trigger delay is therefore correct only when the belt runs at its nominal speed. At other speeds the rejector misses the defective item or strikes a neighbouring good one.

This project studies whether a reinforcement learning agent can learn to compensate for these fluctuations. Our contributions are:

1. an MDP formulation of the rejector-timing and belt-speed control problem;
2. an open, lightweight simulator of the line (`environment.py`);
3. a tabular Q-learning agent (`q_learning.py`) that outperforms a fixed-delay baseline in this simulator;
4. an analysis of the learned policy, its sensitivity to the learning-rate schedule, and the influence of the throughput term in the reward.

The original assignment suggested PPO (Schulman et al., 2017) or DQN (Mnih et al., 2015). Because the course restricts the project to non-deep reinforcement learning, we use classical tabular Q-learning with discretized state and action spaces instead.

---

## 2. Problem Formulation

### 2.1 Line layout

```
 camera          trigger sensor     rejector
   |                   |               |
 --o-------------------o---------------o------>  belt direction
 x = 0             x = 400 mm       x = 500 mm  (+/- 10 mm window)
```

An encoder measures belt speed. The camera marks defective items, and this information is carried with each item in a first-in-first-out (FIFO) queue. When a defective item reaches the trigger sensor, the controller schedules the rejector to fire after a delay chosen by the agent.

| Parameter | Value |
|---|---|
| Simulation step | 10 ms |
| Nominal belt speed | 1.0 m/s |
| Camera-to-rejector distance (L) | 500 mm |
| Sensor-to-rejector distance (Z) | 100 mm |
| Rejector capture window | ±10 mm |
| Minimum gap between items | 50 mm |
| Item arrival probability per step | 0.25 (if the gap allows) |
| Defect rate | 15 % |
| Valve recharge time after firing | 120 ms (12 steps) |
| Episode length | 1000 steps (10 s) |

### 2.2 Belt speed model

The measured speed is the sum of a motor term that follows the speed command with lag and a correlated random disturbance:

$$m_{t+1} = m_t + 0.25\,(v^{*}_{\text{level}} - m_t), \qquad n_{t+1} = 0.9\,n_t + \sigma\,\varepsilon_t, \quad \varepsilon_t \sim \mathcal{N}(0,1)$$

$$v_t = \operatorname{clip}(m_t + n_t,\; 0.3,\; 1.8), \qquad \sigma = 0.06$$

Speeds are expressed relative to the nominal speed. Each item advances by $v_t \cdot v_{\text{nom}} \cdot \Delta t$ per step. The disturbance is a single autoregressive process that stands in for load changes, friction and electrical effects.

### 2.3 MDP definition

| Element | Definition |
|---|---|
| **State** | (1) measured belt speed in 5 bins (thresholds 0.82, 0.94, 1.06, 1.18 of nominal); (2) distance of the nearest defective item to the rejector in 5 bins (thresholds 100, 115, 200, 300 mm; if no defective item is on the belt, the distance is treated as infinite and falls into the farthest bin); (3) valve ready or not. Total: 5 × 5 × 2 = **50 states** |
| **Action** | (1) change of the speed level by −1, 0 or +1 over five levels (0.70, 0.85, 1.00, 1.15, 1.30 of nominal); (2) trigger delay of 70, 90, 110 or 130 ms. Total: 3 × 4 = **12 actions** |
| **Reward** | +10 defective item correctly rejected; −10 defective item missed; −5 good item rejected; −0.5 empty shot (no item in the window); −0.5 per speed level changed; +0.02 × motor speed per step (throughput term) |
| **Transition** | Stochastic simulator dynamics described in Section 2.2 |

**Macro-step for rejection outcomes.** When a defective item crosses the trigger sensor, the environment advances the simulation in 10 ms steps, holding the speed level fixed, until all scheduled rejector commands have been executed. The outcome is thus credited to the decision that selected the delay. In preliminary experiments without this treatment, the tabular agent did not outperform the fixed-delay baseline (other design changes were made at the same time, so this is not a controlled comparison). We attribute this to the hidden and delayed consequences of the delay choice, which violate the Markov property of the discretized state. As a consequence, an episode always lasts 1000 simulation steps, but the agent makes fewer than 1000 decisions.

---

## 3. Method

We use tabular Q-learning (Watkins and Dayan, 1992; Sutton and Barto, 2018) with an ε-greedy behaviour policy. After each decision the Q-table is updated with

$$Q(s,a) \leftarrow Q(s,a) + \alpha \,\big[\, r + \gamma \max_{a'} Q(s',a') - Q(s,a) \,\big]$$

where the bootstrap term is dropped at the end of an episode. The discount factor is applied per decision, not per 10 ms simulation step. The Q-table is initialized with zeros.

| Hyperparameter | Value |
|---|---|
| Learning rate α | linearly decayed from 0.3 to 0.02 over the 4000 episodes |
| Discount factor γ | 0.95 |
| Exploration rate ε | linearly decayed from 1.0 to 0.05 over the first 2400 episodes (60 %), then constant |
| Training episodes | 4000 |

Linear annealing of ε with a floor is a common schedule (it was also used in Mnih et al., 2015). The values were chosen as reasonable defaults and were not tuned.

---

## 4. Experimental Setup

**Evaluation protocol.** The greedy policy (no exploration, no learning) is evaluated on 100 episodes in a fresh environment (seed 0). During training, a 20-episode greedy evaluation (seed 100) is performed every 250 episodes. The training environment uses seed 3 and the agent's random generator uses seed 5.

**Baselines.**
- *Random:* uniform choice among the 12 actions.
- *Fixed delay:* constant speed level (no speed changes) and a constant 90 ms trigger delay.

**Metrics.** Episode return, defective items correctly rejected, defective items missed, and good items wrongly rejected, all averaged per episode.

---

## 5. Results

### 5.1 Main comparison

| Method | Return | Defective rejected | Defective missed | Good rejected |
|---|---|---|---|---|
| Random | ≈ −310 | 3.5 | 13.2 | 0.7 |
| Fixed delay (90 ms) | 26 | 8.8 | 8.0 | 0.0 |
| Tabular Q-learning | **49** | **11.0** | **7.7** | 0.0 |

Means over 100 evaluation episodes, single training run. No confidence intervals were computed, so small differences should not be over-interpreted.

![Learning curve, method comparison and learned delay policy](sonuclar.png)

*Figure 1. Left: training return (moving average over 100 episodes) and greedy evaluations against the baselines. Middle: counts of rejected, missed and wrongly rejected items. Right: delay chosen by the agent per speed bin versus the theoretical ideal (Z divided by speed).*

### 5.2 Learned policy

In the state (nominal speed, defective item about to reach the sensor, valve ready), the highest-valued action was to keep the speed level and use a 90 ms delay (Q ≈ 1.39). In the "very fast" speed bin the agent selected 70 ms, which matches the theoretical ideal. In the slower bins, however, it kept 90 ms instead of the ideal 110–130 ms, so the delay policy is only partially converged.

### 5.3 Sensitivity to the learning rate

With a constant α = 0.1 the greedy return fluctuated considerably between checkpoints and runs (periodic evaluations ranged from roughly 16 to 65; for example, about 22 after 4000 episodes and about 56 after 3000 episodes in separate runs), and in the 4000-episode run it did not exceed the fixed-delay baseline. The decaying schedule (0.3 → 0.02) gave 49. With one run per setting, this suggests, but does not prove, that annealing α reduces the influence of stochastic outcomes on the Q-values.

---

## 6. Limitations and Future Work

- The camera and trigger sensor are assumed perfect. Misclassification and sensor errors are not modelled.
- Items never change order or slip on the belt, and the encoder is noise-free.
- The pneumatic system is simplified to valve readiness and a fixed recharge time. Air pressure dynamics are not simulated.
- All disturbances are represented by a single autoregressive speed disturbance. Abrupt events such as jams or stoppages are not modelled.
- State and action discretization is coarse, and the delay grid (70–130 ms in 20 ms steps) is close to the capture tolerance.
- Results come from single training runs without statistical testing. Repeating the experiments over multiple seeds is the most important next step.
- Future work could add sensor and camera noise, finer or adaptive discretization, function approximation, and a physical valve model.

---

## 7. Reproducibility

### Repository contents

| File | Description |
|---|---|
| `environment.py` | Conveyor line simulator (class `KonveyorOrtami`). Running it directly executes a quick sanity test of the random and fixed-delay baselines |
| `q_learning.py` | Training, evaluation, comparison and plotting |

Running `q_learning.py` also generates `q_tablosu.npy` (the learned Q-table, shape 50 × 12) and `sonuclar.png` (Figure 1).

### Requirements

Python 3 with `numpy` and `matplotlib`:

```
pip install numpy matplotlib
```

### Run

Keep both files in the same folder, because `q_learning.py` imports the environment class from `environment.py`:

```
python3 q_learning.py
```

In our test environment, training took roughly two to three minutes on a single CPU core.

### Note on the source code

Identifiers and comments in the source code are in Turkish. Key terms:

| Turkish | English |
|---|---|
| `durum` | state |
| `eylem` | action |
| `odul` | reward |
| `bolum` | episode |
| `urunler` | items (products) |
| `hatali` | defective |
| `gecikme` | delay |
| `hiz` / `motor` | measured speed / motor speed |
| `valf` | valve |
| `itici` | rejector (pusher) |
| `dogru` / `kacan` / `yanlis` | correctly rejected / missed / wrongly rejected |

---

## References

1. Watkins, C. J., & Dayan, P. (1992). Q-learning. Machine learning, 8(3), 279-292.
2. Sutton, R. S., Barto, A. G., & Barto, A. (1998). Reinforcement learning: An introduction (Vol. 1, No. 1, pp. 9-11). Cambridge: MIT press.
3. Mnih, V., Kavukcuoglu, K., Silver, D., Rusu, A. A., Veness, J., Bellemare, M. G., ... & Hassabis, D. (2015). Human-level control through deep reinforcement learning. nature, 518(7540), 529-533
4. Schulman, J., Wolski, F., Dhariwal, P., Radford, A., & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv preprint arXiv:1707.06347.