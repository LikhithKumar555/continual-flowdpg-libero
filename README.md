# Teaching a robot arm new tasks without forgetting old ones

Student project at Bielefeld University, winter semester 2026/27.
**Still in progress, about 50% done.**

## The idea

Robots are usually trained once and then left as they are. I am testing what happens when a
robot keeps learning: new tasks arrive one by one, and after each one I check whether it can do
the new task and still do the old ones.

Everything runs in a simulator called LIBERO, with tasks like "pick up the bowl and put it on the
plate". I compare two ways of learning. The simple one copies human demonstrations (behaviour
cloning). The other, FlowDPG, adds a second network that scores the robot's moves and uses that
score to try to improve them.

## What I have done

- Set up training and testing on a university GPU machine.
- Added FlowDPG to an existing robot learning library (LeRobot) without changing the library.
- Found why one trained robot scored 0% instead of 82%: the simulator showed it bigger camera
  images than it had learned from. One setting fixed it.
- Wrote a program that works through a series of tasks on its own and carries on where it
  stopped. When the GPU machine went down for a week, no finished work was lost.
- Ran five versions of the method side by side over three tasks, each task tested 50 times.

## What I found so far

- On a single task, both methods reach about 90%.
- Over three tasks in a row, behaviour cloning keeps every task between 88% and 96%. FlowDPG
  ends at 61% on average, so its extra network makes things worse once there is more than one
  task.
- Keeping the old training data is what stops forgetting. A version that only learns from the
  newest task gets it to 100% and drops every earlier task to 0%.

## Next

Repeat these runs with a second random seed, test whether FlowDPG does better if its extra
network only starts steering later, then run all 10 tasks and write the report.

## Running it

```bash
python scripts/continual.py --method fdpg_cumulative --suite libero_spatial --order 0 1 2 --seed 0
```

Full technical details are in [docs/technical_notes.md](docs/technical_notes.md).
