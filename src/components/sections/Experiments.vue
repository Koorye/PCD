<script setup>
import SectionHead from '../SectionHead.vue'
import ExperimentSimpler from './ExperimentSimpler.vue'
import ExperimentReal from './ExperimentReal.vue'
import ExperimentFactors from './ExperimentFactors.vue'
</script>

<template>
  <section id="experiments" class="sec">
    <SectionHead
      index="06"
      kicker="Experiments"
      title="What the plugin buys, and where"
      lede="Three policy backbones, nine simulated tasks and six real-world tasks — consistently better, at the cost of inference time."
    />

    <p class="experiments__intro">
      All three policies are treated as black boxes: PCD only reads the action distribution for
      OpenVLA and sampled actions for Octo and π₀ (24 KDE samples per diffusion pass). Simulation
      runs use Point, Box and Grounding DINO annotations on every task; the real-world runs fine-tune
      π₀ with LoRA on ten demonstrations per task and evaluate 20 randomized trials on an AGILEX
      PIPER 6-DoF arm.
    </p>

    <div class="protocol" aria-label="Evaluation protocol">
      <div class="protocol__cell">
        <p class="protocol__value">9</p>
        <p class="protocol__label">Simulation tasks</p>
        <p class="protocol__sub">5 Google Robot · 4 WidowX · 300 trials each</p>
      </div>
      <div class="protocol__cell">
        <p class="protocol__value">6</p>
        <p class="protocol__label">Real-world tasks</p>
        <p class="protocol__sub">AGILEX PIPER · 20 randomized trials each</p>
      </div>
      <div class="protocol__cell">
        <p class="protocol__value">3</p>
        <p class="protocol__label">Policies</p>
        <p class="protocol__sub">OpenVLA · Octo · π₀</p>
      </div>
      <div class="protocol__cell">
        <p class="protocol__value">3</p>
        <p class="protocol__label">Annotation schemes</p>
        <p class="protocol__sub">Point · Box · Grounding DINO</p>
      </div>
    </div>

    <ExperimentSimpler />
    <ExperimentReal />
    <ExperimentFactors />

    <div class="findings">
      <div class="subhead">
        <h3>What the numbers say</h3>
        <p class="subhead__meta">9 simulation · 6 real-world</p>
      </div>
      <div class="prose findings__copy">
        <p>
          <strong>It travels across policies.</strong> Over the nine-task average, PCD improves
          OpenVLA, Octo and π₀ by up to <strong>50.6%</strong>, <strong>29.7%</strong> and
          <strong>8.9%</strong> in relative success rate. The strongest baseline still gains, so
          the effect is not an artefact of a weak policy.
        </p>
        <p>
          <strong>It is not an annotation artefact.</strong> Point, Box and Grounding DINO all lift
          the baselines. Automatic detection is not a weak substitute: GDINO is the best of the
          three on OpenVLA and Octo, and comparable on π₀; none of the schemes needs task-specific
          tuning.
        </p>
        <p>
          <strong>Six for six in the real world.</strong> π₀ improves on every task, averaging
          <strong>+108%</strong> success for <strong>+24%</strong> task time. The hardest task,
          Stack Cube, goes from 5% to 10%; the same PCD hyperparameters are used across simulation
          and real-world tasks.
        </p>
      </div>
    </div>
  </section>
</template>

<style scoped>
.experiments__intro {
  margin: 0;
  color: var(--ink-body);
  font-size: var(--fs-lead);
  line-height: 1.62;
}

.protocol {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  margin-top: 2rem;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
}

.protocol__cell {
  padding: 1rem 1.2rem 1rem 0;
}

.protocol__cell + .protocol__cell {
  padding-left: 1.2rem;
  border-left: 1px solid var(--line);
}

.protocol__value {
  margin: 0;
  color: var(--ink);
  font-family: var(--ff-display);
  font-size: clamp(1.45rem, 1.2rem + 0.8vw, 1.8rem);
  font-weight: 500;
  letter-spacing: -0.03em;
  line-height: 1.1;
}

.protocol__label {
  margin: 0.4rem 0 0;
  color: var(--ink);
  font-size: 0.88rem;
  line-height: 1.4;
}

.protocol__sub {
  margin: 0.12rem 0 0;
  color: var(--ink-mute);
  font-size: 0.72rem;
  line-height: 1.45;
}

.findings {
  margin-top: 2.8rem;
}

.findings__copy {
  margin-top: 0.4rem;
}

.findings__copy p {
  margin-bottom: 1em;
}

@media (max-width: 900px) {
  .protocol {
    grid-template-columns: repeat(2, minmax(0, 1fr));
  }

  .protocol__cell:nth-child(3) {
    border-top: 1px solid var(--line);
  }

  .protocol__cell:nth-child(4) {
    border-top: 1px solid var(--line);
  }

  .protocol__cell:nth-child(odd) {
    padding-left: 0;
    border-left: 0;
  }
}

@media (max-width: 560px) {
  .protocol {
    grid-template-columns: minmax(0, 1fr);
  }

  .protocol__cell {
    padding: 0.9rem 0;
  }

  .protocol__cell + .protocol__cell {
    padding-left: 0;
    border-left: 0;
    border-top: 1px solid var(--line);
  }
}
</style>
