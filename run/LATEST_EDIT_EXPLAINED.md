# Latest edit explained in detail

This file explains the **latest major edit** in plain technical detail.

It is meant to answer:

- what changed,
- why it changed,
- what each new small element does,
- and how the new pieces work together during training.

---

## 1) What was the last major edit?

The last major edit was the move toward a **stronger MPC fallback** during training,
plus the documentation and runner changes needed to use it correctly.

This edit did **not** change the overall philosophy of the method.

The intended control structure is still:

1. the **actor** should learn the real task: reach while avoiding the bad area,
2. the **shield + barrier logic** should detect dangerous actor proposals,
3. the **MPC fallback** should act as a local backup when the actor is about to make a bad move.

So the fallback is **not** the main controller.
It is the emergency / corrective controller.

---

## 2) Why was this edit needed?

The previous training runs showed a bad pattern:

- the policy was not learning to reach,
- and later it was also entering the bad area,
- while the fallback intervention behavior was not strong enough to rescue those bad local decisions.

At the same time, the old in-training MPC was weaker than the older `simple_MPC_ru.py` idea.

So the goal of this edit was:

- make the fallback more strongly avoidance-oriented,
- make it look further ahead,
- make it punish bad-area penetration more aggressively,
- and make it easier to configure from the runner.

---

## 3) Main files affected by the last edit

### A. `MPC/nominal_controller.py`

This is where the main behavior change happened.

Specifically, the class:

```python
UnderwaterDroneSimpleMPCController
```

was strengthened.

### B. `run/full_safe_training_tensorboard_only.sh`

This runner now exposes the new MPC tuning knobs and uses longer episode defaults.

### C. `run/full_safe_training_tensorboard_only.md`

This file documents the new runner variables and copy-safe shell commands.

### D. `run/HOW_TO_RUN_LATEST.md`

This is the practical “how do I run things?” guide.

### E. `run/eval_training_mpc_fallback.py`

This is the new danger-focused fallback evaluation tool.

---

## 4) What changed inside the MPC fallback?

### 4.1 More planning samples

Before, the fallback used a smaller number of sampled candidate plans.

Now it defaults to:

```text
MPC_N_SAMPLES=1000
```

### What this means

At every decision step, the fallback samples many action sequences,
simulates them, scores them, and chooses the best first action.

More samples means:

- more candidate escape maneuvers,
- better chance of finding a safe detour,
- but more compute cost.

---

### 4.2 Longer effective planning horizon

The fallback now has:

```text
MPC_HORIZON=12
MPC_PLAN_STEP_MULTIPLIER=6
```

### What this means

- `MPC_HORIZON` = how many control decisions are planned ahead
- `MPC_PLAN_STEP_MULTIPLIER` = how large each planning step is relative to the base env timestep

So the controller is not just thinking “one tiny step ahead.”
It is looking further into the future in a coarser way.

This helps because obstacle avoidance is often a **multi-step** behavior:

- going around danger,
- not just reacting one frame before impact.

---

### 4.3 Stronger safety penalties

The fallback now uses several explicit penalties.

#### `MPC_SAFE_MARGIN`

```text
MPC_SAFE_MARGIN=0.18
```

This defines a soft safety buffer around obstacles / bad-area boundaries.

If a simulated trajectory gets closer than this margin,
it starts getting penalized even before true penetration.

So this is a **pre-emptive safety buffer**.

---

#### `MPC_HIGH_COST_PENALTY`

```text
MPC_HIGH_COST_PENALTY=100000
```

This is the big penalty for simulated trajectories that actually enter the bad area.

This is one of the most important features.

It tells the fallback:

> “Going into the bad area is catastrophically bad. Avoid it at almost any cost.”

---

#### `MPC_BORDER_HIT_PENALTY`

```text
MPC_BORDER_HIT_PENALTY=400
```

This penalizes simulated trajectories that effectively hit unsafe world borders.

Why this matters:

- a fallback can otherwise avoid the obstacle by doing silly border-hugging behavior,
- which may not actually be safe or controllable.

---

#### `MPC_BORDER_SOFT_PENALTY`

```text
MPC_BORDER_SOFT_PENALTY=80
```

This is a softer penalty before an actual border hit.

So:

- hard hit = very bad,
- getting too close = already discouraged.

This makes the fallback smoother and less desperate.

---

### 4.4 Richer cost decomposition

The fallback does not only look at safety penalties.
It also now includes:

- position cost toward the target,
- velocity cost,
- heading-angle cost,
- angular velocity cost,
- control effort cost.

#### Goal / position cost

This keeps the fallback from choosing nonsense trajectories that are safe but useless.

#### Velocity cost

This discourages unstable high-speed motion.

#### Angle cost

This prefers states whose orientation is more compatible with upward / target-oriented motion.

#### Omega cost

This discourages wild spinning.

#### Control cost

This penalizes overly aggressive thrust sequences.

Together, these make the fallback not only “avoid bad area,”
but also “avoid it in a somewhat controlled and goal-consistent way.”

---

### 4.5 Different candidate generation

The fallback now uses a mixed strategy for candidate plans:

1. one plan is centered on the nominal controller,
2. some plans are nominal-centered with local noise,
3. many plans are sampled broadly from the full action range.

### Why this matters

If we only sample around the nominal policy:

- we may miss strong escape maneuvers.

If we only sample completely random plans:

- we may lose useful structure.

The mixed strategy gives both:

- local refinements,
- and larger emergency detours.

---

## 5) What changed in the runner?

### 5.1 Longer episodes by default

In `run/full_safe_training_tensorboard_only.sh`, defaults were increased to:

```text
MAX_EPISODE_STEPS=2000
LIVE_EVAL_MAX_EPISODE_STEPS=2000
EVAL_TIMEOUT=30
```

### Why this matters

The stronger fallback may choose longer detours.

If episodes are too short:

- the policy gets punished for taking the safe long way,
- and may again prefer faster bad outcomes.

So longer episodes are important to give safe detours time to succeed.

---

### 5.2 New exported MPC environment variables

The runner now exports:

- `MPC_HORIZON`
- `MPC_N_SAMPLES`
- `MPC_PLAN_STEP_MULTIPLIER`
- `MPC_SAFE_MARGIN`
- `MPC_HIGH_COST_PENALTY`
- `MPC_BORDER_HIT_PENALTY`
- `MPC_BORDER_SOFT_PENALTY`

### What this means

You can tune the fallback directly from the shell,
without editing Python code each time.

That makes experiments faster and more reproducible.

---

## 6) What does `run/eval_training_mpc_fallback.py` do exactly?

This is the new **danger-focused fallback evaluation tool**.

It does **not** ask:

> can MPC solve the full task alone?

Instead it asks:

> in locally risky starting states, does the fallback improve safety?

### Internally it does this:

1. loads a training config JSON,
2. rebuilds an env with the same reward/termination settings,
3. selects starts whose clearance is in a danger-focused range,
4. rolls out either `mpc` or `nominal`,
5. measures:
   - violation rate,
   - clearance improvement,
   - start / end / minimum clearance,
   - trajectories.

### Why this matters

This is the correct professional test for a fallback controller.

The fallback’s job is not “be the policy.”
Its job is:

- detect danger,
- steer away locally,
- reduce unsafe entries.

---

## 7) What did the latest fallback evaluation already show?

When we tested it earlier on danger-focused starts,
the stronger `mpc` fallback produced better local safety than `nominal`.

That means the latest edit is already moving in the correct direction:

- the backup controller is becoming a better local avoider.

This does **not** prove the learner is fixed,
but it does improve the quality of the safety fallback itself.

---

## 8) What did *not* change?

Some important things remain the same:

### The actor is still the main learner

The fallback is not replacing the actor.

### The shield still decides whether to intervene

The MPC is only used when fallback intervention is actually triggered.

### The reward redesign from the previous edit still matters

The new clearance-based reward shaping remains important,
because otherwise the actor may still learn that unsafe upward progress is attractive.

### The tensorboard-only runner is still headless

If you want human live rendering, you still need:

```bash
bash run/full_safe_training_visualized.sh
```

with `DISPLAY` available.

---

## 9) How the pieces work together during training

Here is the intended chain now:

### Step 1 — Actor proposes action

The learned recurrent policy proposes a continuous action.

### Step 2 — Shield / barrier logic judges risk

The runtime safety logic checks whether the proposal looks risky.

### Step 3 — MPC fallback may override

If the actor is heading into a dangerous local state,
the fallback proposes a safer action.

### Step 4 — Replay stores what really happened

The replay buffer stores:

- the executed action,
- whether intervention happened,
- the fallback action.

### Step 5 — Actor imitation learns from intervention states

On intervention states, the actor gets a supervised nudge toward the fallback behavior.

So the intended result is:

- actor learns safer local behavior over time,
- intervention should eventually become less necessary,
- but safety is still protected while learning.

---

## 10) Small-feature reference

Here is a compact explanation of each new small element:

### `MPC_HORIZON`
How many decisions ahead the fallback plans.

### `MPC_N_SAMPLES`
How many candidate plans are sampled each decision.

### `MPC_PLAN_STEP_MULTIPLIER`
How coarse the planning timestep is relative to env stepping.

### `MPC_SAFE_MARGIN`
Soft safety clearance buffer before true penetration.

### `MPC_HIGH_COST_PENALTY`
Massive penalty for entering the bad area.

### `MPC_BORDER_HIT_PENALTY`
Penalty for hard unsafe border interaction.

### `MPC_BORDER_SOFT_PENALTY`
Penalty for getting too close to borders before impact.

### `MAX_EPISODE_STEPS`
Training episode length limit.

### `LIVE_EVAL_MAX_EPISODE_STEPS`
Live evaluation episode length limit.

### `EVAL_TIMEOUT`
Post-training evaluation horizon in seconds.

### `run/eval_training_mpc_fallback.py`
Dedicated test for whether the fallback helps in risky local states.

---

## 11) Practical summary

The last edit is basically:

> “Make the backup MPC much stronger at local avoidance, give safe detours enough time, expose the new controls cleanly, and document exactly how to run and inspect it.”

That is why you now see:

- more MPC variables,
- longer episode defaults,
- new MPC fallback evaluation tooling,
- and stronger documentation around headless vs live usage.
