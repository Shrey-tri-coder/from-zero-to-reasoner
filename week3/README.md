# Week 3: GRPO from scratch (midterm)

Goal: write GRPO yourself, in plain PyTorch, and watch it turn a weak model into a better one using only right/wrong rewards.
About 8-10 hours. Due **Sunday 3 Jan, end of day**. Tag: `midterm` (not `week3`).

This is the most important week of the project. From next week a library does this for you, so this is where you get to see what's inside.

## Read

You may go through these in order:

1. [Spinning Up, PPO](https://spinningup.openai.com/en/latest/algorithms/ppo.html) (~45 min): where the ratio and the clipping come from. PPO-Clip is the part you need
2. [DeepSeekMath](https://huggingface.co/papers/2402.03300) (~1.5 h): the section that introduces GRPO. You may skip the data and pretraining parts
3. [DeepSeek-R1](https://huggingface.co/papers/2501.12948) (~1 h): the R1-Zero part, for what this algorithm did at scale
4. Want more? [Schulman, Approximating KL Divergence](http://joschu.net/blog/kl-approx.html) (~20 min): where the odd-looking KL formula in TODO 5 comes from

By the end you may be able to explain why GRPO needs no value network, what happens to a group where every answer is wrong, what the ratio corrects for, and what the KL term protects you from.

## Set up

On your fork press **Sync fork**, then `git pull` (or clone again):

```
cd from-zero-to-reasoner/week3
pip install torch matplotlib jupyter
jupyter notebook grpo_from_scratch.ipynb
```

No GPU needed, everything runs on a CPU.

In Colab: File > Open notebook > GitHub, paste your fork's link and pick `week3/grpo_from_scratch.ipynb`. Colab doesn't save back to GitHub by itself, so when you're done use File > Save a copy in GitHub, download the plots from the Files panel, and add them to `week3/` in your fork.

## Run

Run the cells from the top. The notebook trains a tiny transformer on 2-digit addition, stops early so it stays bad at it, and then hands over to your GRPO. It stops at the first TODO you haven't finished.

With everything filled in and the default settings, it looked like this. Your numbers will differ a bit:

```
base accuracy: 26.0% sampled, 40.9% greedy
step  100  reward 0.40  held-out 45.2%  mixed groups 62%  kl 0.228
step  200  reward 0.52  held-out 59.5%  mixed groups 78%  kl 0.216
step  300  reward 0.71  held-out 66.4%  mixed groups 53%  kl 0.245
```

Training takes about a minute or two. With other seeds, held-out accuracy ended somewhere between 60% and 75%. If yours stays flat, something in the loss is off, even if the checks pass.

## Your tasks

1. Finish the 6 TODOs. Each one is a few lines and has a check right below it:
   1. sample in groups
   2. log-probs of the completion, with a mask
   3. group advantages
   4. the clipped objective
   5. KL to the reference model
   6. the full loss
2. Run the training and save `reward_curve.png` (the notebook does it for you).
3. Try at least two experiments from the "Break it" section, changing one thing at a time, and plot them together in `experiments.png`.
4. Write `NOTES.md` (below). AI tools are fine for getting unstuck, but these notes should be in your own words.

Behind on week 1 or 2? You may do this one first and catch up after, it doesn't need them.

## Submit

You may push these to your fork and add the tag `midterm`:

- `week3/grpo_from_scratch.ipynb`: TODOs done, saved with its outputs
- `week3/reward_curve.png`: reward and held-out accuracy going up
- `week3/experiments.png`: your experiments in one figure
- `week3/NOTES.md`: about a page (at least 80 words). Walk through your loss code line by line, then say what your experiments showed and whether it surprised you

```
git tag midterm
git push origin midterm
```

More on tagging is in the [main README](../README.md#submitting).

## Think about

- In week 1 the baseline was a learned V(s). Here it's the group's average reward. What do you gain, and what do you give up?
- A group with 1 right answer out of 8 gives that answer a much bigger advantage than a group with 7 out of 8. Is that what you'd want?
- On the very first update of each batch the ratio is exactly 1. So why does the gradient still point somewhere useful?
- The model got better at sums without ever seeing a correct answer. Where did the new skill come from?
- Which groups would be mixed for the task you picked in week 2? What will you do if almost none are?
