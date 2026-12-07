<script setup>
import motivation from '../mds/motivation.mdx'
import SectionHead from '../SectionHead.vue'
const base = import.meta.env.BASE_URL
</script>

<template>
  <section id="motivation" class="sec">
    <SectionHead
      index="04"
      kicker="Motivation"
      title="Policies latch onto the wrong cues"
      lede="Task-irrelevant visual factors are enough to break a strong robot policy."
    />

    <div class="split">
      <figure class="fig split__fig">
        <div class="fig__frame">
          <img :src="base + 'motivation.png'" alt="Attention maps and failure cases of the baseline policy"
            width="792" height="704" loading="lazy" decoding="async" />
        </div>
        <figcaption class="fig__cap">
          <span class="fig__label">Fig. 02</span>
          <span class="fig__text">Moving the light or the drawer handle is enough to shift OpenVLA's attention and drop its success rate by 36% and 32%.</span>
        </figcaption>
      </figure>

      <div class="prose split__text">
        <motivation />
      </div>
    </div>

    <figure class="fig cam">
      <div class="fig__frame">
        <img :src="base + 'cam.png'" alt="CAM visualizations for OpenVLA across nine SIMPLER tasks"
          width="1674" height="638" loading="lazy" decoding="async" />
      </div>
      <figcaption class="fig__cap">
        <span class="fig__label">Fig. 03</span>
        <span class="fig__text">
          CAM for OpenVLA across the nine SIMPLER tasks. Red boxes mark regions the policy
          over-emphasizes although they are irrelevant to the task; blue boxes mark target regions
          it overlooks. The policy often reads the background instead of the object.
        </span>
      </figcaption>
    </figure>
  </section>
</template>

<style scoped>
.split {
  display: grid;
  grid-template-columns: minmax(0, 0.95fr) minmax(0, 1.05fr);
  gap: clamp(1.6rem, 4vw, 3rem);
  align-items: center;
}

.split__fig {
  margin: 0;
}

.cam {
  margin-top: 2.2rem;
}

@media (max-width: 860px) {
  .split {
    grid-template-columns: minmax(0, 1fr);
    gap: 1.6rem;
  }

  .split__fig {
    max-width: 520px;
  }
}
</style>
