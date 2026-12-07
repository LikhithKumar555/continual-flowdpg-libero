# Continual learning for a robot arm policy (LIBERO)

University project, Bielefeld University (Faculty of Technology), winter semester 2026/27.

**Status: in progress, about 45% done** (see the table further down).

## What the project is about

A robot policy is usually trained once and then frozen. In a factory that keeps getting new
product variants, that is not enough: the robot should learn each new task and still remember the
old ones.

I test this in simulation with LIBERO, a set of robot arm tasks such as "pick up the bowl and put
it on the plate". Tasks arrive one at a time. For each new task the robot:

1. is tested on it before any training,
2. gets a few demonstrations of it,
3. trains on all the data collected so far,
4. practises the task itself and keeps those attempts, successful or not,
5. is tested again on every task it has seen.

The question is whether a method called FlowDPG helps here. It adds a second network (a "critic")
that scores the robot's actions, and uses that score to improve the policy. I compare it with
plain behaviour cloning, which only copies the demonstrations.

## What I built

- **Training setup.** LeRobot's flow-matching policy running on LIBERO on a university GPU
  machine (RTX 4090), with evaluation that gives the same result each time it is repeated.
- **FlowDPG.** The method from the paper, added on top of LeRobot's policy without changing
  LeRobot itself.
- **Practice loop.** The robot collects 50 attempts per round, they are added to the dataset and
  training continues.
- **Task sequence runner.** It runs the five comparisons the project asks for, can be stopped and
  restarted without losing work, and pauses by itself when my supervisor has the GPU booked.
- **Evaluation.** A results table per method (rows: after each task, columns: each task) with the
  usual scores for learning and forgetting.
- **Tests.** 75 automated tests.

## Results so far

All numbers are success rates in the simulator.

| Experiment | Behaviour cloning | FlowDPG |
| --- | --- | --- |
| One task, demonstrations only, 3 runs (50 tests each) | 74%, 82%, 68% | 86%, 52%, 64% |
| One task, after 4 practice rounds (200 tests) | 182 / 200 | 181 / 200 |
| Three tasks in a row, average at the end (10 tests per cell) | still running | 70% |

What this tells me so far:

- Practice rounds raise one task from about 72% to about 92%. Behaviour cloning with the same
  amount of training gets the same, so the gain comes from training longer, not from the critic.
- Over three tasks, FlowDPG learns each new task and keeps the first one. The second task drops
  from 70% to 40% once the third arrives. With 10 tests per cell that is still uncertain, so I
  am re-testing every cell with 50 tests.
- A policy that never trains on the new tasks ends at 30%, so continual training clearly does
  something.

## Problems I ran into

- A policy scored 0% instead of 82%. The simulator gave it larger camera images than it was
  trained on; setting the image size to 256x256 fixed it.
- Training the policy on its own practice attempts made it worse every round (72% down to 10%).
  I checked the saved data frame by frame and it was correct. The fix that works for now: the
  policy learns only from the demonstrations and the practice attempts only train the critic.
- Disk space, unstable remote connections and a machine outage. Every long run now saves its
  progress as it goes, so it can carry on where it stopped.

## Progress

| Part | Status |
| --- | --- |
| Behaviour cloning on one task | Done |
| FlowDPG on one task | Done, no gain over behaviour cloning yet |
| Task sequence runner and evaluation | Done |
| Pilot of all five comparisons (3 tasks, 1 seed) | Almost done |
| Full experiment (10 tasks, 3 seeds, second task order) | Not started, needs the university cluster |
| Extra comparisons (how data is sampled, optimiser reset) | Not started |
| Final report | Not started |

## Next steps

1. Finish the pilot and compare all five methods.
2. Find out why the policy cannot learn from its own attempts (my main guess is that actions are
   planned in blocks of 24 steps, and the saved attempts cut those blocks in the wrong places).
3. Run the full experiment on the cluster and write the report.

## Running it

Needs LeRobot with the LIBERO and training extras, and a GPU.

```bash
export DATA=/path/to/data
python scripts/continual.py --method fdpg_cumulative --suite libero_spatial --order 0 1 2 --seed 0
python scripts/report.py $DATA/continual/<run name>/cells.jsonl
```

`--dry_run` prints what would run without starting anything. Technical details (formulas,
design choices, every script) are in [docs/technical_notes.md](docs/technical_notes.md).

## Main files

```
scripts/flowdpg_patch.py    FlowDPG and the critic
scripts/continual.py        runs a task sequence for one method
scripts/collect_rollouts.py lets the policy practise and saves the attempts
scripts/report.py           results table and scores
tests/                      automated tests
```
