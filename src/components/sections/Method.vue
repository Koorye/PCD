<script setup>
import method from '../mds/method.mdx'
import SectionHead from '../SectionHead.vue'
const base = import.meta.env.BASE_URL
</script>

<template>
  <section id="method" class="sec">
    <SectionHead
      index="05"
      kicker="Method"
      title="Contrast the object, not the scene"
      lede="PCD reweights the policy's own action distribution using an object-masked counterpart, at test time."
    />

    <figure class="fig">
      <div class="fig__frame">
        <img :src="base + 'method.webp'" alt="Overview of the Policy Contrastive Decoding pipeline" width="1583"
          height="633" loading="lazy" decoding="async" />
      </div>
      <figcaption class="fig__cap">
        <span class="fig__label">Fig. 04</span>
        <span class="fig__text">
          The original observation <em>o</em> and its object-masked counterpart <em>ô</em> are both passed
          to the same policy; the resulting action distributions are contrasted before execution.
        </span>
      </figcaption>
    </figure>

    <div class="prose method__prose">
      <method />
    </div>

    <div class="mech">
      <div class="subhead">
        <h3>Track2Mask <span class="subhead__part">· one annotation, then tracking</span></h3>
        <p class="subhead__meta">Object masking</p>
      </div>

      <figure class="fig">
        <div class="fig__frame">
          <img :src="base + 'track2mask.webp'" alt="Track2Mask: annotate the object, track and segment it with SAM 2, then inpaint it"
            width="1725" height="652" loading="lazy" decoding="async" />
        </div>
        <figcaption class="fig__cap">
          <span class="fig__label">Fig. 05</span>
          <span class="fig__text">
            One annotation in the first frame is enough: SAM 2 tracks and segments the target
            through the trajectory, and inpainting produces the object-masked counterpart used by PCD.
          </span>
        </figcaption>
      </figure>

      <ol class="mech__steps">
        <li>
          <span class="mech__n">01</span>
          <b>Annotate once</b>
          Give a Point or Box prompt, or let Grounding DINO detect the target in the initial observation.
        </li>
        <li>
          <span class="mech__n">02</span>
          <b>Track and segment</b>
          SAM 2 follows the object through every subsequent observation, so the mask stays aligned with the scene.
        </li>
        <li>
          <span class="mech__n">03</span>
          <b>Inpaint the object</b>
          LaMa erases the segmented region to produce the object-masked observation ô — what the policy sees when it has to ignore the target.
        </li>
      </ol>

      <div class="prose mech__prose">
        <p>
          <strong>One annotation is enough.</strong> The first frame is the only one that needs a
          prompt. A person can give a Point or a Box, or Grounding DINO can detect the target from
          the language instruction; SAM 2 then propagates that mask through the trajectory and LaMa
          removes the region. The manual cost is one interaction per trajectory, not one per step.
        </p>
        <p>
          <strong>The mask is only as precise as the annotation.</strong> A human Point or Box tends
          to isolate the object the instruction names; an open-vocabulary detector may return the
          whole cabinet for “drawer”. The ablation in Analysis shows that all three schemes improve
          the policies, with GDINO strongest on OpenVLA and Octo and comparable on π₀. No single
          scheme wins every task, but none of them requires a different PCD hyperparameter.
        </p>
        <p>
          <strong>The masked set can change with the task.</strong> For “move A near B”, all
          task-relevant objects are masked at once, which outperforms masking one at a time. For a
          long-horizon instruction such as “open the top drawer, then put the apple in it”, the
          masked set follows the current sub-task — a plan an LLM can supply.
        </p>
      </div>

      <p class="mech__note">
        <b>For diffusion policies.</b> KDE-PM turns 24 sampled actions into a per-dimension
        probability with a Gaussian kernel and bandwidth <em>b</em>; PCD then contrasts
        <em>p</em> and <em>p̂</em> exactly as in Eq. 2. No retraining and no model weights are needed.
      </p>
    </div>

    <div class="compat">
      <p class="compat__kicker">
        <span class="sec-head__dot" aria-hidden="true"></span>
        Figure / Plugin
      </p>
      <h3 class="compat__title">One plugin, both policy families</h3>

      <div class="compat__diagram">
        <div class="family f1">
          <span class="family__kind">Autoregressive</span>
          <span class="family__name">OpenVLA</span>
        </div>
        <div class="connector c1">
          <span class="connector__label">native action probabilities</span>
          <span class="connector__line"></span>
        </div>

        <div class="pcd">
          <span class="pcd__name">PCD</span>
          <span class="pcd__sub">training-free</span>
        </div>

        <svg class="arrow" viewBox="0 0 24 24" aria-hidden="true">
          <path d="M4 12h15M14 6l6 6-6 6" fill="none" stroke="currentColor" stroke-width="1.6"
            stroke-linecap="round" stroke-linejoin="round" />
        </svg>

        <div class="out">
          <span class="out__name">Enhanced actions</span>
          <span class="out__sub">at test time</span>
        </div>

        <div class="family f2">
          <span class="family__kind">Diffusion</span>
          <span class="family__name">Octo · π₀</span>
        </div>
        <div class="connector c2">
          <span class="connector__label">KDE-PM estimation</span>
          <span class="connector__line"></span>
        </div>
      </div>

      <p class="compat__note">
        Autoregressive policies expose action probability distributions natively, while diffusion-based
        policies obtain them through KDE-based probabilistic modeling (KDE-PM). Either way, PCD plugs in at
        test time — no fine-tuning, no access to model weights.
      </p>
    </div>
  </section>
</template>

<style scoped>
.method__prose {
  margin-top: 1.8rem;
}

.mech {
  margin-top: clamp(2.4rem, 4vw, 3.4rem);
  padding-top: 1.4rem;
  border-top: 1px solid var(--line);
}

.mech__steps {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: clamp(1.2rem, 2.4vw, 2rem);
  margin: 1.5rem 0 0;
  padding: 0;
  list-style: none;
}

.mech__steps li {
  padding-top: 0.7rem;
  border-top: 1px solid var(--line-strong);
  color: var(--ink-soft);
  font-size: 0.9rem;
  line-height: 1.55;
}

.mech__n {
  display: block;
  margin-bottom: 0.35rem;
  color: var(--accent);
  font-family: var(--ff-mono);
  font-size: 0.68rem;
  letter-spacing: 0.08em;
}

.mech__steps b {
  display: block;
  margin-bottom: 0.2rem;
  color: var(--ink);
  font-size: 0.95rem;
  font-weight: 600;
}

.mech__prose {
  margin-top: 1.6rem;
}

.mech__prose p {
  margin-bottom: 0.95em;
}

.mech__note {
  margin: 1.4rem 0 0;
  padding-left: 1rem;
  border-left: 2px solid var(--line-strong);
  color: var(--ink-soft);
  font-size: var(--fs-small);
  line-height: 1.65;
}

.mech__note b {
  color: var(--ink);
  font-weight: 600;
}

@media (max-width: 760px) {
  .mech__steps {
    grid-template-columns: minmax(0, 1fr);
    gap: 1rem;
  }
}

.compat {
  margin-top: clamp(2.4rem, 4vw, 3.4rem);
  padding-top: 1.4rem;
  border-top: 1px solid var(--line);
}

.compat__kicker {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  margin: 0 0 0.55rem;
  color: var(--ink-mute);
  font-size: 0.72rem;
  font-weight: 500;
  letter-spacing: 0.12em;
  text-transform: uppercase;
}

.compat__title {
  font-size: var(--fs-h3);
  font-weight: 500;
  letter-spacing: -0.018em;
}

/* Column 1 family · 2 connector · 3 PCD · 4 arrow · 5 output */
.compat__diagram {
  display: grid;
  grid-template-columns: minmax(0, 0.9fr) minmax(0, 1.1fr) auto 40px minmax(0, 0.85fr);
  grid-template-areas:
    'f1 c1 pcd arrow out'
    'f2 c2 pcd arrow out';
  gap: 14px 12px;
  align-items: stretch;
  margin-top: 1.5rem;
}

.f1 { grid-area: f1; }
.f2 { grid-area: f2; }
.c1 { grid-area: c1; }
.c2 { grid-area: c2; }

.family {
  display: flex;
  flex-direction: column;
  justify-content: center;
  padding: 0.7rem 1rem;
  border: 1px solid var(--line-strong);
  border-radius: var(--r-sm);
  background: var(--paper);
}

.family__kind {
  color: var(--ink-mute);
  font-size: 0.64rem;
  font-weight: 500;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}

.family__name {
  margin-top: 0.15rem;
  color: var(--ink);
  font-size: 0.95rem;
  font-weight: 500;
}

.connector {
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 0.35rem;
}

.connector__label {
  color: var(--ink-mute);
  font-size: 0.68rem;
  line-height: 1.3;
  text-align: center;
}

.connector__line {
  position: relative;
  width: 100%;
  height: 1px;
  background: var(--line-strong);
}

.connector__line::after {
  content: '';
  position: absolute;
  right: 0;
  top: 50%;
  transform: translateY(-50%);
  border-left: 5px solid var(--line-strong);
  border-top: 3.5px solid transparent;
  border-bottom: 3.5px solid transparent;
}

.pcd {
  grid-area: pcd;
  align-self: center;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  min-height: 84px;
  padding: 0.9rem 1.4rem;
  border-radius: var(--r-sm);
  background: var(--accent);
  color: #fff;
  text-align: center;
}

.pcd__name {
  font-family: var(--ff-display);
  font-size: 1.25rem;
  font-weight: 600;
  line-height: 1.2;
  letter-spacing: -0.01em;
}

.pcd__sub {
  margin-top: 0.2rem;
  color: rgba(255, 255, 255, 0.75);
  font-size: 0.65rem;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}

.arrow {
  grid-area: arrow;
  align-self: center;
  justify-self: center;
  width: 24px;
  height: 24px;
  color: var(--accent);
}

.out {
  grid-area: out;
  align-self: center;
  display: flex;
  flex-direction: column;
  justify-content: center;
  min-height: 74px;
  padding: 0.8rem 1rem;
  border: 1px solid rgba(31, 95, 150, 0.3);
  border-radius: var(--r-sm);
  background: var(--accent-tint);
  text-align: center;
}

.out__name {
  color: var(--accent-deep);
  font-size: 0.9rem;
  font-weight: 600;
}

.out__sub {
  margin-top: 0.1rem;
  color: var(--ink-mute);
  font-size: 0.68rem;
}

.compat__note {

  margin: 1.3rem auto 0;
  color: var(--ink-mute);
  font-size: 0.82rem;
  line-height: 1.65;
  text-align: center;
}

@media (max-width: 820px) {
  .compat__diagram {
    grid-template-columns: minmax(0, 1fr);
    grid-template-areas:
      'f1'
      'c1'
      'f2'
      'c2'
      'pcd'
      'out';
    gap: 10px;
    justify-items: stretch;
  }

  .arrow {
    display: none;
  }

  .connector__line {
    width: 72px;
  }

  .pcd {
    min-height: 0;
  }

  .compat__note {
    text-align: left;
  }
}
</style>
