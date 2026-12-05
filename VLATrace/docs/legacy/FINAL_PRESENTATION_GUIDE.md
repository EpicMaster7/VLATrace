# RolloutLab: Final Capstone Presenter Playbook

**Presentation:** VCG Chi Dev, December 2026  
**Main slides:** 1–13 (about 5–7 minutes including ~75 seconds of demo)  
**Appendix slides:** 14–15 for questions

## Open with this (30 seconds; slides 1–2)

> Imagine a robot trying to place a red block into a tray. It misses the grasp. From the result alone, we know it failed, but not whether it had the wrong location for the block or whether its actuators failed to carry out the plan. Those failures look similar until you inspect both the policy's intent and the actions that actually ran. That's the problem I wanted to explore with RolloutLab.

## Explain your product idea (35 seconds; slides 3–4)

> I'm interested in the software infrastructure around vision-language-action systems. Instead of training a large VLA from scratch, I wanted to explore a debugging layer that records instructions, observations, future action chunks, executed actions, and outcomes. Robotics tools like Rerun and Foxglove already have powerful multimodal viewers, so I focused the project on the gap between what the controller expected and what actually happened. To keep a realistic semester scope, I started with an offline synthetic prototype, where I control and know the failures, before attempting real VLA integration.

## Show what exists (45 seconds; slides 5–6)

> The current stack has a Python 2D kinematic simulator, an eight-step chunked **scripted** controller, a recorder that separates observed state, true simulated state, predicted actions, and applied movement, a diagnostics/DTW analysis module, and a browser viewer. The FastAPI backend has episode and comparison endpoints, while the standalone HTML bundles the dataset for a no-install demo. I've generated five reproducible cases: two baseline successes, two distinct failures, and one targeted recovery. The seven automated Python tests are passing.

## Lead with a concrete failure (40 seconds; slides 7–8)

> In the stale-perception case, the block shifts at step 9. The controller keeps an old object position, attempts a grasp, and misses at step 11. The observation-to-world gap spikes, while commanded and executed movement still match. In the actuator case, at step 20 the simulator starts applying only 29 percent of the commanded displacement. The action gap spikes, while the observation gap stays zero. That tells us these are different problems despite both ending in failure.

## Show the improvement (30 seconds; slide 9)

> I added a small recovery experiment. The same block shift still happens at step 9, but this time the controller refreshes its observation and discards the outdated action chunk, forcing a replan. It then completes the task in 28 steps, whereas the stale-perception case times out after 49. It's a controlled synthetic experiment, but it shows the debugging loop I wanted: reproduce, observe, intervene, retest.

## Discuss the algorithm honestly (30 seconds; slide 10)

> For comparing runs of different durations I used dynamic time warping, with a state distance over end-effector position, true object position, and holding status. The stale-perception failure has a much higher average aligned distance than the noisy successful run. But DTW isn't a root-cause detector. In fact, its current threshold **misses** the actuator failure, even though the execution-gap signal flags it. That was an important design lesson: one global comparison score cannot replace targeted diagnostics.

## Live demo (60–90 seconds; slide 11)

1. Have `RolloutLab_Final_Interactive_Demo.html` open in Chrome **before** starting the slideshow, ideally at 80–90% zoom.
2. Select **Failure · stale perception** in the episode sidebar. Click the **Observation / world mismatch** diagnostic or scrub to **step 9**. The purple outlined circle is the stale observed object location, while the orange square is where the object really is in the simulator.
3. Click **Planned / actual grasp mismatch** to jump to **step 11**. Show the action-chunk inspector: the plan assumes holding, but actual `holding` is false.
4. Select **Failure · actuator lag** and click **Command / execution mismatch**, jumping to **step 20**. Compare commanded and executed deltas and the plot.
5. Select **Recovery · refreshed perception**. Select/seek **step 9** to show a replan. Then click play or scrub to the last step. The episode outcome is **success**.
6. Return to the deck.

**Critical:** The word “policy” in the UI refers to the **handwritten chunked controller**, not an inference-trained VLA. The demo uses 2D normalized XY coordinates, not real camera data or a realistic 3D physics engine. Say this once clearly. Avoid phrases such as “SmolVLA successfully picked up the block” or “the AI diagnosed the failure.”

## Reflection and next steps (45 seconds; slides 12–13)

> The useful thing I learned was to decompose the system: first define what an episode records, then validate signals on failures with known causes, then build replay and comparison. I also saw that an attractive visualization doesn't automatically imply a useful diagnostic. The next three engineering gates are real pretrained VLA rollouts in a compatible simulator, native LeRobot ingestion of video and Parquet, and actual evaluation across previously unseen failures. The prototype validates a workflow, not yet a real-world robotics tool.

## Close (10 seconds)

> The project started with a simple question: when a robot fails, can we reconstruct what it thought would happen and compare it against what actually happened? RolloutLab is my first attempt at making that difference inspectable.

---

## What the numbers actually mean

| Run | Outcome | Steps | DTW mean distance to clean | First diagnostic |
|---|---|---:|---:|---|
| Clean | Success | 28 | 0.00000 | None |
| Noisy repeat | Success | 29 | 0.00492 | None |
| Stale observation | Failure | 49 | 0.15727 | Observation mismatch at step 9 |
| Actuator under-delivery | Failure | 49 | 0.03007 | Command/execution mismatch at step 20 |
| Refresh + replan | Success | 28 | 0.04606 | None |

The “49-step failure” value is a maximum simulation horizon, not 49 failed user attempts. The DTW distances are dimensionless heuristic comparison metrics, not success probabilities, predictive accuracies, or causal scores.

## Likely Q&A

**Is this actually a VLA?**  
Not yet. The current controller is scripted and uses 2D numerical coordinates with a fixed task instruction. A real VLA requires visual inputs and learned action generation. The prototype specifically tests the surrounding debugger before that integration.

**Where did the robot data come from?**  
I generated five deterministic cases with a small Python 2D kinematic simulator. It records 12 steps/sec and plans actions in 8-step chunks. Two fault types are injected deliberately to provide known ground truth: stale object observation from step 9 and 29% actuator under-delivery from step 20.

**Isn't this just a dashboard?**  
The viewer is one part of the system. The implemented technical core also includes a structured record of policy intent vs. applied motion, controlled fault generation, distinct diagnostic signals, DTW alignment, episode import/export, and an API. The synthetic limitations are real, and the next step is seeing how well this design translates to genuine VLA trajectories.

**Why not Rerun or Foxglove?**  
Both are much more mature general-purpose viewers. This is an experimental, narrower workflow focused on chunked action plans, their execution, success/failure, and alignment across episodes. A production system could ultimately use one of those viewers underneath rather than replace it.

**What's a chunk?**  
The scripted planner produces eight future XY/gripper commands at once. The recorder stores all eight, not only the command sent at the current step, so you can inspect the planned future and whether it became stale.

**What does dynamic time warping do?**  
It aligns trajectories by minimizing cumulative weighted state differences, allowing one run to be slower or longer than another. In the prototype it uses end-effector XY, true object XY, and holding status. It cannot prove the reason for a failure, and its current threshold misses the actuator-lag case.

**What's the design flaw in the current diagnostics?**  
The observation-to-world metric requires simulation ground truth. A physical robot won't provide its exact true object location by default. A real implementation would need a trusted external measurement, consistency checks, or a different uncertainty-aware signal. That's a major next-step research question.

**Did you build a simulator or train a robot?**  
The simulator is a small kinematic model written in Python, with a handwritten controller. No learning or pretrained policy was used in the tested examples.

**Was AI used in development?**  
Be transparent if asked. Much of the code was produced with AI coding assistance. The defensible technical contribution to explain is the project scope, the data contract and fault scenarios, the diagnostic tests and results, and the limitations you can demonstrate. Don't imply you individually wrote or validated a component that you haven't personally reviewed.

**Why didn't you train a VLA?**  
The resource/dependency risk was high, especially access to suitable model inference and simulator integration. I chose an offline proof of concept with controlled failures to establish the debugging workflow first. That means the final result is a foundation for VLA integration, not a demonstrated VLA system.

**What did the fix change?**  
At step 9 of the recovery run, the simulator updates the observed block location and clears the queued future action chunk, causing replanning. The same perturbation can then be handled by the controller. This is a scripted intervention under controlled conditions.

## Demo backup plan

- **First choice:** open the standalone HTML file in a modern Chrome browser. It loads the sample episodes without a server or internet connection.
- **Second choice:** show slides 7–10. They include renderings and plots generated from the same episode records.
- **Third choice:** present the PDF deck if PowerPoint fonts or screen sharing misbehave.
- Run `python -m pytest -q` from the source project root to verify the Python backend tests. The original codebase has seven passing tests after the recovery extension. The browser demo should be checked on your own laptop before presenting.

## Do tonight, in order

1. Download the `.pptx`, `.pdf`, `.html` and source `.zip` locally.
2. Open the HTML in Chrome and ensure you can click episodes, seek steps, and see the recovery run.
3. Present once aloud with a timer. Aim for about 5 minutes of speaking plus ~75 seconds of demo. If the presentation window is short, skip slide 3 or 10 and spend more time on the failure and fix.
4. Read `app/simulator.py` and `app/analysis.py` enough to explain exactly which fields and checks create the result.
5. Keep the PDF and screenshots open as offline backup.
