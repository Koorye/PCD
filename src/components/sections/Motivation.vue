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
      <figure class="fig split__fig fig--borderless">
        <div class="fig__frame">
          <img :src="base + 'motivation.webp'" alt="Attention maps and failure cases of the baseline policy"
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
        <img :src="base + 'cam.webp'" alt="CAM visualizations for OpenVLA across nine SIMPLER tasks"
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
  align-items: stretch;
}

.split__fig {
  align-self: start;
  margin: 0;
}

/* Let the copy fill the height of the figure beside it: the paragraph
   spacing absorbs the slack at widths where the text sets shorter. */
.split__text {
  display: flex;
  flex-direction: column;
  justify-content: space-between;
}

/* Fig. 2 is a screenshot rather than a plotted figure: let it sit on the
   page without a drawn frame. */
.split__fig .fig__frame {
  border: 0;
  border-radius: 0;
}

/* Tune the right column to the height of the figure on the left. The
   paragraphs come from MDX, so they are reached with :deep. */
.split__text :deep(p) {
  margin-bottom: 1.45em;
}

.split__text :deep(p:last-child) {
  margin-bottom: 1.45em;
}

.cam {
  margin-top: 2.2rem;
}

@media (max-width: 1000px) {
  .split {
    grid-template-columns: minmax(0, 1fr);
    gap: 1.6rem;
  }

  .split__text {
    justify-content: flex-start;
  }

  .split__fig {
    max-width: 520px;
  }
}
</style>
