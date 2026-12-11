# PVP RL (Minecraft 26.3 Fabric mod + C trainer)

This project builds a **client-side Fabric mod for Minecraft Java 26.3** that loads a trained policy checkpoint and controls your local player (move/aim/attack) on any server, plus the C trainer that trained it.  

**Constraint honored:** the *mod* is in Java. The *training framework* (PPO, simulator, self-play, checkpointing, bridge) is in **low-level C** (C11) with no Python, no GPU, and no external ML libraries. All training runs on CPU only.

## What is included

- `trainer/` — C11 PPO + GAE trainer, headless fast simulator, self-play snapshot pool, evaluation, checkpointing, and a stdin/stdout bridge for in-game online training.
- `mod/` — **client-only** Fabric mod (Minecraft 26.3, Mojang official mappings). It loads a C-trained checkpoint (`pvprl/checkpoints/actor_latest.bin`) and, when started, drives your local player with the policy (move/strafe/quantized turn/jump/sprint/attack), targeting the nearest player (or mob). Commands: `/pvprlplay load <path>`, `/pvprlplay start`, `/pvprlplay stop`, `/pvprlplay status`. There is no server-side component.
- `shared/` — canonical spec (`spec.json`, `spec.h`) for observations/actions/rewards/constants.
- `README.md` — this file.

## Toolchain / versions (looked up, not guessed)

Looked up from Fabric's official pages:

- Fabric announcement for 26.3: https://fabricmc.net/2026/09/15/263.html  
  - Minecraft: **26.3** (Wilderness Bound, 2026-09-15)
  - Fabric Loader: **0.19.5** recommended at announcement time (I used **0.20.1**, latest stable on meta.fabricmc.net)
  - Loom: **1.17** at announcement time (I used **1.20.1**, latest stable on maven.fabricmc.net)
  - Gradle: **9.6.0** recommended at announcement time
- Fabric develop page: https://fabricmc.net/develop/
- Fabric API versions (maven metadata): https://maven.fabricmc.net/net/fabricmc/fabric-api/fabric-api/maven-metadata.xml  
  - Selected Fabric API for 26.3: **0.169.0+26.3**

**This environment:**
- Java: OpenJDK 27.0.1.1 (compatible with Java 25 target)
- Gradle: 9.9.3
- GCC: 16.2.1
- CMake: available

> Note: The mod is configured for Minecraft **26.3** with Mojang official names (`net.fabricmc.fabric-loom` / official mappings). If you run it on a different 26.x build, align the Fabric API version to that exact game version.

## RL design (shared by simulator and mod)

### Observations (21 floats, relative to fighter's facing)
1. `rel_forward` (opponent relative forward position, normalized)
2. `rel_right` (opponent relative right position)
3. `rel_vel_forward` (relative velocity forward)
4. `rel_vel_right` (relative velocity right)
5. `distance` (normalized)
6. `self_health`
7. `opp_health`
8. `self_attack_cd` (0..1)
9. `opp_attack_cd` (0..1)
10. `self_hurt_time` (0..1)
11. `opp_hurt_time` (0..1)
12. `self_on_ground` (0/1)
13. `opp_on_ground` (0/1)
14. `wall_forward` distance (normalized)
15. `wall_back` distance
16. `wall_left` distance
17. `wall_right` distance
18. `facing_dot` (how much self faces opponent, -1..1)
19. `self_vel_y` (vertical velocity, normalized; falling = crit window)
20. `opp_vel_y` (opponent vertical velocity, normalized)
21. `self_sprint_active` (0/1; sprinting blocks crits)

### Actions (6 discrete heads, human-limited)
- `move`: back / none / forward
- `strafe`: left / none / right
- `turn`: quantized mouse/aim yaw delta (9 bins): `-36°/tick`, `-18°`, `-9°`, `-3°`, none `0`, `+3°`, `+9°`, `+18°`, `+36°` — fine tracking through snap flicks (execution is proportional to the angle to target, capped by the chosen bin). Legacy 5-bin checkpoints auto-migrate on load in both the C trainer and the mod (each new turn row takes the nearest old row); fine-tune from them with `--resume` / `train-mt --checkpoint`, or train fresh.
- `jump`: no / yes
- `sprint`: no / yes
- `attack`: no / yes (range **3.0**, cooldown **10 ticks**, damage **6.0**, ~26° facing cone — closer to the client's crosshair-on-hitbox requirement; aim execution snaps proportionally to the predicted lead point whenever the policy isn't deliberately turning away)

### Rewards
- `+1.0 * damage dealt`
- `-1.0 * damage taken` (getting hit hurts, so not getting hit pays off directly)
- `+1.0` per landed hit (`REW_HIT_BONUS`, on top of the per-damage reward), plus `+0.5` for a precise hit (`REW_PRECISE_HIT_BONUS`, landed at facing dot ≥ 0.94)
- crits carry **no flat bonus** (`REW_CRIT_BONUS = 0`): a hit landed while falling (airborne, `vy < 0`) **and not sprinting** deals `1.5×` damage (9.0), mirroring vanilla crits (sprinting blocks crits, so sprint must be released for the falling hit) — the multiplied damage is the whole payoff, which keeps crit spam from dominating grounded combos
- jump-attack setup: jumping off while in striking range facing the opponent **arms** a 15-tick window, but the setup pays no flat bonus (`REW_JUMP_ATTACK_BONUS = 0`) — a timed crit's 1.5× damage is the only payoff. Every takeoff costs `2.0` (`REW_TAKEOFF_COST`), setups that connect non-crit or expire cost another `1.0` (`REW_JUMP_FAIL_PENALTY`), and takeoffs without the setup conditions cost `0.5` more (`REW_JUMP_WASTE_PENALTY`) — blind jump/crit spam is unprofitable, so grounded combos are the default payoff path
- `+3.0` for hitting while the opponent is out of reach (`REW_SAFE_HIT_BONUS`): the opponent could not hit back that tick because their attack is on cooldown, they are facing away outside the attack cone, or you are in hurt i-frames
- `+2.0` for hit-and-disengage (`REW_DISENGAGE_BONUS`): land a hit, then leave the opponent's attack range within 12 ticks without taking damage (cancelled if you get hit first)
- `+2.0` for dodging (`REW_DODGE_BONUS`): the opponent swings and misses at near-striking range (within `attack_range + 1.0`) while you are not in hurt i-frames and you had landed a hit recently; the range + recent-hit gates stop pacifist farming it without fighting
- `+1.0` for a patient strike (`REW_PATIENT_HIT_BONUS`): a landed hit with no attack presses during the preceding cooldown, plus `+0.02`/tick for waiting ready — on cooldown, in striking range facing the opponent, not pressing (spacing discipline)
- combo `+3.0` per level (`REW_COMBO_BONUS_PER_LEVEL`, capped at level 6): consecutive grounded untouched hits within 50 ticks escalate (up to +18/hit); taking a hit **or landing a crit** breaks the chain — sustained grounded pressure is its own payoff path and clearly out-earns blind crit spam, crits are a separate deliberate option
- `-0.5` per whiffed swing (`REW_WHiff_PENALTY`) and `-0.05` per attack pressed during cooldown (`REW_EARLY_PRESS_PENALTY`) — strike only when aligned and ready (hit spacing); the client also spaces pulses to the held weapon's real full-charge delay
- aim-jitter penalty (up to `-0.06`/tick, scaled by this tick's yaw-step change) so steady tracking beats direction-flipping; precise-aim shaping is cubic in facing dot and paid only in striking range
- `+5.0` win / `-5.0` loss, plus on a kill win up to `+2.0` scaled by the winner's remaining health and `+3.0` more for a flawless win (no damage taken all episode)
- small ±1.25 for timeout health advantage (timeout wins get no kill-win bonuses)
- `-0.001` per tick (anti-stall)
- `-0.01`/tick while the opponent is out of striking range (`REW_RANGE_PENALTY`, never fades) plus small distance-closing shaping: the aim bonus (`aim_distance_scale_initial=0.01`) fades over training, but base approach shaping never does — passivity at range is never free
- `+0.03`/tick for sprinting toward the opponent while actually closing out-of-range distance (`REW_SPRINT_CLOSE_BONUS`, gated on closing so orbiting can't farm it) — sprinting to engage must pay, or greedy deployment never sprints
- `-0.02`/tick for holding one strafe direction past 30 ticks while engaged (`REW_STRAFE_STUCK_PENALTY`) — one-way orbiting is predictable; flips reset the streak

The canonical constants are in `shared/spec.h` and `shared/spec.json`. The C trainer and Java mod both use the same values.

## Training method (C trainer)

- **PPO (actor-critic)** with **GAE** (gamma=0.99, lambda=0.95, clip=0.2)
- Small MLP: **2 hidden layers x 64 units** (ReLU), separate actor/critic
- **Self-play with snapshot pool**: 80% latest policy, 20% older snapshots (configurable)
- **Headless fast simulator** in C (no Minecraft dependency), runs much faster than 20 TPS
- Checkpoints saved as raw `.bin` files (`actor_latest.bin`, `critic_latest.bin`, pool snapshots)
- Evaluation vs scripted baseline and vs snapshot pool, CSV metrics
- Online bridge mode for continued training inside Minecraft (`bridge --online-train`)

## Build

### 1) Build the C trainer (CPU only)

```bash
cd trainer
cmake -S . -B build
cmake --build build -j
```

Binary: `trainer/build/pvprl_trainer`

### 2) Build the Fabric mod (Java 25 / MC 26.3)

```bash
cd mod
gradle build
```

Jar: `mod/build/libs/pvprl-0.1.0.jar`

> If you don't have Gradle installed system-wide, you can use the Gradle wrapper from a Fabric example project or install Gradle 9.6+.

## Train (headless, fast)

```bash
./trainer/build/pvprl_trainer train \
  --steps 10000000000 \
  --rollout 4096 \
  --eval-every 2000000 \
  --save-every 1000000 \
  --snapshot-every 1000000 \
  --scripted-prob 0.25 \
  --out ./run1
```

## Train multithreaded against itself

This runs **multithreaded self-play PPO training only** (CPU, no networking, no human opponent):

```bash
./trainer/build/pvprl_trainer train-mt \
  --checkpoint ./run1/actor_latest.bin \
  --save ./run1/actor_latest.bin \
  --out ./run1 \
  --threads 0   # 0 = auto (CPU count); or set e.g. 4
```

Stop with `Ctrl+C` (checkpoints are saved on exit, and periodically while running).

Outputs:
- `run1/actor_latest.bin` (policy checkpoint used by mod)
- `run1/critic_latest.bin`
- `run1/pool/actor_*.bin` (self-play snapshots)
- `run1/metrics.csv` (win rate vs scripted/pool, avg length, avg damage)

Quick smoke test:

```bash
./trainer/build/pvprl_trainer selftest
```

Evaluate a checkpoint vs scripted baseline:

```bash
./trainer/build/pvprl_trainer eval --actor ./run1/actor_latest.bin --episodes 200 --scripted
```

## Play in Minecraft (client-side, any server)

1. Install Fabric Loader for Minecraft **26.3** and Fabric API **0.169.0+26.3** (or matching your exact 26.3 build).
2. Put `mod/build/libs/pvprl-0.1.0.jar` into your `mods/` folder.
3. Copy your trained checkpoint to:
   - `<gameDir>/pvprl/checkpoints/actor_latest.bin`
4. Join any world/server (singleplayer or multiplayer), then in chat:
   - `/pvprlplay start` — auto-loads the checkpoint above and takes control of your player (targets nearest player, else nearest mob). `/pvprlplay stop` releases control.
   - `/pvprlplay load <path>` — load a specific checkpoint (relative paths resolve against the game dir).
   - `/pvprlplay status` — show loaded model / target / state.

The mod is fully client-side: no server component, no arena, no spawned fighters, and no server restrictions. It pauses while a menu is open (mouse released).

## Bridge protocol (C trainer standalone)

Line-based stdin/stdout:

- `ACT <18 floats>` -> `A <6 ints>`
- `ACTSAMPLE <18 floats>` -> `A <6 ints>`
- `STEP <18 obs floats> <6 action ints> <reward> <done>` -> `OK ...` / `OK UPDATE ...`
- `SAVE` -> `OK SAVED <path>`
- `CLOSE`

The C trainer's `bridge` mode still implements this protocol for external/console use; the client mod itself does inference directly from the checkpoint file and does not spawn a server or trainer process.

## Logging / metrics

- Trainer: `metrics.csv` with win rate vs scripted and vs pool, avg length, avg damage.
- Mod: `<gameDir>/pvprl/mod_matches.csv` with per-match winner, ticks, and damage dealt/taken.

## Safety / scope

- Fully client-side: it only moves/aims/attacks with your own local player in your own client, on whatever server/world you joined. There is no server-side code.
- When control is enabled it takes over movement/aim/attack — use `/pvprlplay stop` (or open a menu) to regain control immediately.
- No packet spoofing or remote control beyond normal client inputs/actions.

## What I verified (real runs)

I verified the following in this environment:

- ✅ `cmake --build trainer/build -j` — C trainer compiles cleanly (only minor warnings fixed; final build succeeds).
- ✅ `./trainer/build/pvprl_trainer selftest` — passes (forward pass, sim rollout, PPO update, checkpoint save/load, determinism).
- ✅ `./trainer/build/pvprl_trainer train --steps 4000 ...` — runs, produces checkpoints, pool snapshots, and `metrics.csv`.
- ✅ `./trainer/build/pvprl_trainer bridge ...` — responds to `PING/ACT/SAVE/CLOSE` over stdio.
- ✅ `gradle --console=plain classes` in `mod/` — Java mod compiles successfully against Minecraft 26.3 + Fabric API 0.169.0+26.3 (official mappings).

## What I could NOT verify

- ❌ I did **not** launch a real Minecraft 26.3 client/server with Fabric Loader in this environment (no GUI/game runtime session was executed here). The mod compiles against the 26.3 mapped jar, but in-game runtime behavior (entity movement feel, attack timing parity with vanilla, command UX) should be sanity-checked in an actual single-player 26.3 world.
- ❌ I did **not** run long PPO training to convergence (only smoke runs). The RL loop, rewards, checkpoints, and self-play pool work, but policy quality requires longer training and tuning.
- ❌ Live client-side player control was sanity-checked by the user in-game in earlier iterations (model loading + attacks); re-verify feel/targeting after the yaw/velocity convention fixes.

## Notes / tuning knobs

- Increase training: `--steps 2000000` (or more) for meaningful self-play improvement.
- Adjust opponent mix: `--latest-prob 0.8` (80% latest, 20% older snapshots).
- For in-game realism, you may want to tune movement speed/knockback constants in both `shared/spec.h` and `mod/src/main/java/com/pvprl/Spec.java` together.
- The C bridge uses a raw struct dump for the actor checkpoint (`actor_*.bin`). This is intended for same-machine use (same ABI). The mod's Java loader reads the same little-endian layout.

## Project layout

```text
shared/
  spec.json
  spec.h
trainer/
  CMakeLists.txt
  src/
    main.c net.c/h ppo.c/h sim.c/h pool.c/h metrics.c/h bridge.c/h train_mt.c util.h
mod/
  build.gradle gradle.properties settings.gradle
  src/main/java/com/pvprl/
    PvpRlClientMod.java PlayerController.java MlpPolicy.java
    ScriptedPolicy.java Action.java Spec.java
  src/main/resources/fabric.mod.json
README.md
```
