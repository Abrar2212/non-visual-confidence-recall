# PROJECT.md — what this project is for and what we are trying to do

Read this before any work in this repo. It explains the **purpose** of the project.
How to build it is in `CLAUDE.md`; how to restructure the code is in `RESTRUCTURE.md`.

---

## 1. The project in one paragraph

This is a Final Year Design Project (FYDP, CSE, fourth year) with two outputs: a working system
and an academic report/paper. The system is an assistant for **blind and low-vision (BLV) users**.
A phone worn at chest height takes a photo every 5 seconds. Later, the user asks a spoken
question such as "Where did I leave my keys?" or "What is in front of me?". The system answers
from the photos using a local vision-language model (VLM). **The key point:** before speaking, it
estimates how likely its answer is to be correct, and chooses how to respond: answer confidently,
answer with a warning, collect better evidence, or admit it cannot tell.

**Title:** Calibrated Non-Visual Confidence Communication for Egocentric Episodic Memory Recall in Blind Users.

---

## 2. The problem we are solving

- AI assistants for blind users (VLM apps, AI glasses) often give **wrong answers in a confident voice**.
- A sighted user can glance and catch the mistake. **A blind user cannot check**, so a confident
  wrong answer leads to real harm: searching the wrong place, taking the wrong item, losing trust.
- VLMs' own confidence is poorly calibrated: "90% sure" is often not right 90% of the time.
- Memory questions add new ways to be wrong that the image alone cannot reveal:
  - the photo is **old** and the object has since moved (stale evidence)
  - the **wrong photo** was retrieved, or two photos score almost the same
  - older and newer photos **disagree**

**So the question is not "can the AI answer?" but "does the AI know when it might be wrong, and
does it tell a blind user in a way they can act on?"**

---

## 3. What we are trying to do (research aim)

Build and evaluate a **reliability engine** that sits after the VLM and:

1. **Estimates** P(answer is correct) from 10 evidence features (image quality, visibility,
   directness, retrieval score, retrieval margin, freshness, conflict, consistency, model
   agreement, memory vs scene).
2. **Calibrates** that probability so it is trustworthy (80% means right about 80% of the time).
3. **Decides** one of four actions:
   - **ANSWER**: "Your keys are in your bag, last seen 5 minutes ago."
   - **QUALIFY**: "Probably on the desk, but the photo was blurry. Check by touch."
   - **VERIFY**: "Hold the phone steady and move a bit closer." (collect new evidence, try once more)
   - **ABSTAIN**: "I can't tell reliably. Please ask someone."
4. **Communicates** uncertainty in plain spoken words. Raw probabilities are never spoken.

### Research questions

- **RQ1:** Do evidence features give a better-calibrated P(correct) than the VLM's own confidence?
- **RQ2:** Does a four-action decision policy reduce confident errors while still answering most questions?
- **RQ3:** Do memory-specific features (freshness, conflict, retrieval margin) add value beyond image-only features?
- **RQ4:** Does fine-tuning a VLM make it more accurate but also more overconfident, so a reliability layer is still needed?

### What success looks like

- The headline result: "The full system cut confident errors from X% to Y% of questions while still answering Z%."
- Lower ECE and Brier score than VLM self-confidence (RQ1).
- Ablation shows removing memory features hurts (RQ3).
- Base vs fine-tuned comparison reported honestly (RQ4).
- A live demo showing all four decisions.
- **A negative result is still a result.** Report it honestly; never tune on the test data to make it look good.

---

## 4. What is new vs what already exists

| Part | Status | Our stance |
|---|---|---|
| Egocentric episodic memory, lifelog photo retrieval | Exists (Ego4D episodic memory, NTCIR/LSC lifelog, CapMem) | **Testbed only.** Keep it simple: BM25 + recency. |
| VQA for blind users | Exists (VizWiz) | Used for fine-tuning data. |
| Abstaining VQA on single images | Exists (Whitehead et al., ECCV 2022; VizWiz answerability) | **Closest prior work.** We go beyond it. |
| Memory-aware reliability features | **New** | Core contribution |
| Calibrated P(correct) → 4 actions incl. VERIFY with new evidence | **New** | Core contribution |
| Non-visual, spoken uncertainty for BLV users | **New angle** | Core contribution |
| Base vs fine-tuned calibration comparison | **New angle** | Supporting result |

**Effort priority:** the reliability engine (features, calibration, decisions, evaluation) gets
the time. Memory/retrieval only needs to work well enough to produce realistic errors.

---

## 5. Scope

**In scope**
- Current-scene questions: what is this, colour, on/off, label text.
- Memory questions: where is an object, what state is it in, was a person there.
- 3 local VLMs through Ollama: Qwen3-VL 4B base, Qwen3-VL fine-tuned (LoRA), Gemma 3 4B.
- Own scripted dataset: 5 sessions + 6 scene photo groups, about 120 questions; VizWiz for fine-tuning.

**Out of scope (non-goals)**
- A general chatbot. Off-topic questions get: "I can only answer about things around you or things you've seen."
- Action or event-order questions ("What did I do before lunch?"). Photos 5 s apart miss events.
- Video, AI-glasses hardware, cloud APIs (Gemini, GPT), real-time streaming.
- Beating Gemini/ChatGPT on accuracy. A weaker local model is fine: it makes more mistakes for the reliability engine to catch.
- A formal study with blind participants (listed as a limitation and future work).

---

## 6. Constraints and decisions (and why)

| Decision | Reason |
|---|---|
| Photos every 5 s, not video | Faculty advice: no glasses hardware, no local GPU, battery/heat/storage, near-duplicate frames, bystander privacy. Precedent: SenseCam, NTCIR Lifelog. |
| Local models only, one fine-tuned | Project requirement (no cloud APIs). |
| Scripted sessions | Ground truth comes from the script, so no manual labeling; "last seen" answers are exact. |
| Split by session, never by question | Photos within one session look alike; mixing them inflates results. |
| Fine-tune on VizWiz only | Keeps own sessions purely for evaluation (no leakage). |
| SQLite `memory.db` | Small data (~1,000 photos), one writer, works offline on the demo laptop. |
| Thresholds from precision targets | ANSWER must be right ≥ 90% of the time, QUALIFY ≥ 60%. |

---

## 7. Who this is for

- **End users (target):** blind and low-vision people who need to find objects, check states
  and understand surroundings, and who cannot visually check an AI's answer.
- **Examiners/supervisor:** need a clear contribution, honest evaluation, matrices, multiple
  models, a tuned database, a fine-tuned model and a working demo.
- **Team:** Abrar (fourth-year CSE) and teammates; a work PC, Colab Pro (L4), a demo laptop.
  Deadline: defence in about 8 weeks (late January 2027).

---

## 8. Glossary

- **BLV**: blind and low-vision.
- **Episodic memory**: memory of specific past moments ("where did I put X").
- **Last seen**: the newest photo showing the object before the question; its age = freshness.
- **Calibration**: predicted probability matches observed accuracy. Measured by **ECE** (lower is
  better) and **Brier score** (lower is better).
- **Confident error**: a wrong answer given as ANSWER. The main harm we reduce.
- **Coverage**: share of questions that get ANSWER or QUALIFY.
- **Withheld-correct**: a right answer that ended as ABSTAIN (the cost of caution).
- **Risk–coverage curve**: error rate as more questions are answered, most confident first.
- **Ablation**: removing one feature group to see how much it matters.
- **τA, τQ**: thresholds on calibrated p for ANSWER and QUALIFY.

---

## 9. How to behave when working on this project

- Keep the research focus: when choosing where to spend effort, favour the reliability engine.
- Keep the system honest: never use ground truth as a feature, never tune on evaluation data,
  never put synthetic numbers in the report.
- Keep the user in mind: every spoken reply must be short, plain, and actionable without sight.
- Keep it local: no cloud APIs, no keys.
- When unsure whether something is in scope, check section 5 and ask.