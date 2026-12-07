<script setup>
import SectionHead from '../SectionHead.vue'

const base = import.meta.env.BASE_URL
</script>

<template>
  <section id="analysis" class="sec">
    <SectionHead
      index="07"
      kicker="Analysis"
      title="The knobs are few, and the gains are stable"
      lede="Ablations, inference cost, and checks outside SIMPLER — all reported in the ICLR 2026 paper."
    />

    <div class="block">
      <div class="subhead">
        <h3>Ablations</h3>
        <p class="subhead__meta">9 SIMPLER tasks · 3 policies</p>
      </div>

      <figure class="fig">
        <div class="fig__frame">
          <img :src="base + 'ablations.png'" alt="Ablation curves for alpha, object detectors and inpainting methods"
            width="1662" height="423" loading="lazy" decoding="async" />
        </div>
        <figcaption class="fig__cap">
          <span class="fig__label">Fig. 09</span>
          <span class="fig__text">
            (a) The contrast strength α. (b) The detector used to annotate the target.
            (c) The inpainting method used to erase it. Dotted lines are the baseline
            policies; α = 0 is the baseline.
          </span>
        </figcaption>
      </figure>

      <div class="findings">
        <div class="finding">
          <span class="finding__key">α</span>
          <b>One knob, no cliff.</b>
          Every α &gt; 0 improves all three policies. The best value is 1.0 for Octo,
          0.8 for OpenVLA and 0.2 for π₀ — and the curves stay flat around it.
        </div>
        <div class="finding">
          <span class="finding__key">detect</span>
          <b>Any reasonable annotator.</b>
          Point, Box and Grounding DINO all lift the baseline. GDINO is strongest on
          OpenVLA and Octo and comparable on π₀; no single scheme wins every task.
        </div>
        <div class="finding">
          <span class="finding__key">inpaint</span>
          <b>The mask is not fragile.</b>
          Telea, Navier–Stokes and LaMa all improve the policies; LaMa is best and the
          spread across methods is small.
        </div>
      </div>
    </div>

    <div class="block">
      <div class="subhead">
        <h3>Inference cost</h3>
        <p class="subhead__meta">SIMPLER · per step</p>
      </div>

      <table class="cost">
        <thead>
          <tr>
            <th scope="col">Policy</th>
            <th scope="col">Latency, base</th>
            <th scope="col">Latency, +PCD</th>
            <th scope="col">Memory, base → +PCD</th>
          </tr>
        </thead>
        <tbody>
          <tr><th scope="row">OpenVLA</th><td>0.86 s</td><td>1.77 s</td><td>16.4 → 16.9 GB</td></tr>
          <tr><th scope="row">Octo</th><td>0.21 s</td><td>0.39 s</td><td>2.9 → 3.5 GB</td></tr>
          <tr><th scope="row">π₀</th><td>0.66 s</td><td>1.09 s</td><td>8.5 → 11.7 GB</td></tr>
        </tbody>
      </table>

      <p class="block__note">
        PCD roughly doubles the per-step forward cost, but the robot's physical execution
        dominates: end-to-end task time in the real world rises by 24%. The contrast is also
        more effective than classifier-free guidance on the same π₀ baseline — 68.1% vs 62.7%
        success — for 1.29× CFG's per-step time.
      </p>
    </div>

    <div class="block">
      <div class="subhead">
        <h3>Beyond SIMPLER</h3>
        <p class="subhead__meta">Appendix checks</p>
      </div>

      <div class="beyond">
        <div class="beyond__cell">
          <p class="beyond__value">71.2 → 79.6</p>
          <p class="beyond__label">LIBERO-90 average</p>
          <p class="beyond__sub">miniVLA + VQ h8 + wrist, five tasks · +8.4</p>
        </div>
        <div class="beyond__cell">
          <p class="beyond__value">14% → 36%</p>
          <p class="beyond__label">Many distractors</p>
          <p class="beyond__sub">OpenVLA, pick coke can · 2.6× the success rate</p>
        </div>
        <div class="beyond__cell">
          <p class="beyond__value">53% → 67%</p>
          <p class="beyond__label">Multi-object masking</p>
          <p class="beyond__sub">π₀, carrot plate, both objects masked · +14</p>
        </div>
      </div>
    </div>

    <div class="limits">
      <p class="limits__label">Limitations</p>
      <p>
        PCD needs a second forward pass and a detection-and-segmentation step at every
        observation, roughly doubling per-step latency. It corrects decisions at inference;
        it does not stop a policy from learning spurious correlations in the first place.
        Detection failures reduce PCD to the baseline, and incomplete masks degrade the gain
        gradually — at 60% of the target region left unmasked, the improvement is gone.
      </p>
    </div>
  </section>
</template>

<style scoped>
.block {
  margin-top: 2.6rem;
}

.block:first-of-type {
  margin-top: 1.2rem;
}

.findings {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: clamp(1.2rem, 2.4vw, 2rem);
  margin-top: 1.4rem;
}

.finding {
  padding-top: 0.7rem;
  border-top: 1px solid var(--line-strong);
  color: var(--ink-soft);
  font-size: 0.9rem;
  line-height: 1.55;
}

.finding__key {
  display: block;
  margin-bottom: 0.3rem;
  color: var(--accent);
  font-family: var(--ff-mono);
  font-size: 0.68rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.finding b {
  display: block;
  margin-bottom: 0.2rem;
  color: var(--ink);
  font-size: 0.95rem;
  font-weight: 600;
}

.cost {
  width: 100%;
  border-collapse: collapse;
  font-size: var(--fs-small);
}

.cost th,
.cost td {
  padding: 0.6rem 0.75rem;
  border-bottom: 1px solid var(--line);
  text-align: left;
  font-variant-numeric: tabular-nums;
}

.cost thead th {
  border-bottom-color: var(--line-strong);
  color: var(--ink-mute);
  font-size: 0.68rem;
  font-weight: 500;
  letter-spacing: 0.1em;
  text-transform: uppercase;
}

.cost tbody th {
  color: var(--ink);
  font-weight: 600;
}

.cost td {
  color: var(--ink-soft);
}

.block__note {
  margin: 1.1rem 0 0;
  padding-left: 1rem;
  border-left: 2px solid var(--line-strong);
  color: var(--ink-soft);
  font-size: var(--fs-small);
  line-height: 1.65;
}

.beyond {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 1px;
  margin-top: 0.4rem;
  border-top: 1px solid var(--line);
  border-bottom: 1px solid var(--line);
  background: var(--line);
}

.beyond__cell {
  padding: 1.1rem 1.2rem 1.1rem 0;
  background: var(--paper);
}

.beyond__cell + .beyond__cell {
  padding-left: 1.2rem;
}

.beyond__value {
  margin: 0;
  color: var(--ink);
  font-family: var(--ff-display);
  font-size: clamp(1.45rem, 1.2rem + 0.9vw, 1.9rem);
  font-weight: 500;
  letter-spacing: -0.03em;
  line-height: 1.15;
  font-variant-numeric: tabular-nums;
}

.beyond__label {
  margin: 0.45rem 0 0;
  color: var(--ink);
  font-size: 0.9rem;
  line-height: 1.4;
}

.beyond__sub {
  margin: 0.18rem 0 0;
  color: var(--ink-mute);
  font-size: 0.76rem;
  line-height: 1.45;
}

.limits {
  margin-top: 2.8rem;
  padding-top: 1.2rem;
  border-top: 1px solid var(--line);
}

.limits__label {
  margin: 0 0 0.5rem;
  color: var(--ink-mute);
  font-size: 0.68rem;
  font-weight: 500;
  letter-spacing: 0.16em;
  text-transform: uppercase;
}

.limits p:last-child {
  margin: 0;
  color: var(--ink-soft);
  font-size: var(--fs-small);
  line-height: 1.65;
}

@media (max-width: 900px) {
  .findings,
  .beyond {
    grid-template-columns: minmax(0, 1fr);
  }

  .beyond {
    gap: 1px;
  }

  .beyond__cell {
    padding: 0.9rem 0;
  }

  .beyond__cell + .beyond__cell {
    padding-left: 0;
    border-top: 1px solid var(--line);
  }
}

@media (max-width: 640px) {
  .cost {
    font-size: 0.8rem;
  }

  .cost th,
  .cost td {
    padding: 0.5rem 0.4rem;
  }

  .cost thead th {
    font-size: 0.6rem;
  }
}
</style>
