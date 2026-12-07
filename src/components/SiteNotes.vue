<script setup>
/**
 * The notes rail: the right-hand counterpart of the contents.
 *
 * It glosses the vocabulary a section has just used. It follows the section
 * rather than the scroll position, so it reads as part of the page's typography
 * — no card, no fill, no rule beyond the hairline under its heading.
 */
import { computed } from 'vue'
import { useActiveSection } from '@/composables/useActiveSection'
import { useHeroVisible } from '@/composables/useHeroVisible'

const props = defineProps({
  sections: { type: Array, required: true },
})

const notes = {
  demos: [
    {
      term: 'PCD',
      gloss: 'Policy Contrastive Decoding — a test-time correction that needs no fine-tuning and no access to model weights.',
    },
    {
      term: 'π₀',
      gloss: 'A flow-matching vision-language-action policy; the strongest of the three backbones on real-world tasks.',
    },
    {
      term: 'SIMPLER',
      gloss: 'A real-to-sim benchmark for real-robot policies, with nine Google Robot and WidowX tasks.',
    },
  ],
  poster: [
    {
      term: 'ICLR 2026',
      gloss: 'The paper is published at ICLR 2026; the poster condenses the method, ablations and results.',
    },
    {
      term: 'PCD',
      gloss: 'A plugin that contrasts the policy’s original and object-masked action distributions at inference time.',
    },
  ],
  abstract: [
    {
      term: 'Spurious correlation',
      gloss: 'A statistical dependence between actions and task-irrelevant cues that a policy learns from pre-training trajectories.',
    },
    {
      term: 'Object masking',
      gloss: 'Removing the target object from the observation so the policy must ground its action in the scene.',
    },
    {
      term: 'Contrastive decoding',
      gloss: 'Reweighting the original action distribution by the object-masked one; α sets the strength.',
    },
  ],
  motivation: [
    {
      term: 'Attention map',
      gloss: 'A CAM averaged over the seven action dimensions, showing where the policy looks before it acts.',
    },
    {
      term: 'Distribution shift',
      gloss: 'A change in brightness, texture, spatial layout or distractors between training and test.',
    },
    {
      term: 'OpenVLA',
      gloss: 'A 7B autoregressive vision-language-action policy, used here as the simulation backbone.',
    },
  ],
  method: [
    {
      term: 'Track2Mask',
      gloss: 'Point, Box or Grounding DINO annotations in the first frame, then SAM 2 tracking and inpainting.',
    },
    {
      term: 'KDE-PM',
      gloss: 'Kernel density estimation over 24 sampled actions, giving diffusion policies a per-dimension probability.',
    },
    {
      term: 'α (alpha)',
      gloss: 'The contrast strength in Eq. 2: α = 0 recovers the baseline policy; larger values amplify object evidence.',
    },
  ],
  experiments: [
    {
      term: 'SIMPLER',
      gloss: 'Nine simulation tasks, 300 trials each, on the Google Robot and WidowX platforms.',
    },
    {
      term: 'Grounding DINO',
      gloss: 'The off-the-shelf open-vocabulary detector used to annotate target objects without human prompts.',
    },
    {
      term: 'Real world',
      gloss: 'Six manipulation tasks on an AGILEX PIPER 6-DoF arm, 20 randomized trials per task.',
    },
  ],
  analysis: [
    {
      term: 'Ablation',
      gloss: 'One design choice changed at a time — α, the detector or the inpainting method — averaged over the nine SIMPLER tasks.',
    },
    {
      term: 'Classifier-free guidance',
      gloss: 'A training-free alternative that steers the diffusion loop itself; PCD beats it on the same π₀ baseline.',
    },
    {
      term: 'LIBERO-90',
      gloss: 'A multi-task suite used to test PCD with a multi-view miniVLA policy, averaged over five tasks.',
    },
    {
      term: 'β (beta)',
      gloss: 'Fraction of the target mask left unmasked in the incomplete-masking check; the gain decays as β grows.',
    },
    {
      term: 'Multi-object masking',
      gloss: 'Masking all task-relevant objects at once — the strongest strategy on the paper’s two-object tasks.',
    },
  ],
  citation: [
    {
      term: 'BibTeX',
      gloss: 'The citation entry for the ICLR 2026 paper; copying it is a single click.',
    },
  ],
}

const active = useActiveSection(props.sections)
const heroVisible = useHeroVisible()

const current = computed(
  () => props.sections.find((section) => section.id === active.value) ?? props.sections[0],
)
const currentNumber = computed(() => {
  const index = props.sections.findIndex((section) => section.id === current.value?.id)
  return index >= 0 ? String(index + 1).padStart(2, '0') : ''
})
const currentNotes = computed(() => notes[active.value] ?? [])
</script>

<template>
  <aside
    class="notes"
    :data-hidden="heroVisible ? 'true' : 'false'"
    :aria-hidden="heroVisible ? 'true' : 'false'"
    aria-label="Notes"
  >
    <p class="notes__label">Notes</p>
    <p class="notes__ctx">
      <span v-if="currentNumber" class="notes__num">{{ currentNumber }}</span>
      {{ current?.label }}
    </p>

    <dl :key="active" class="notes__list">
      <div v-for="note in currentNotes" :key="note.term" class="notes__item">
        <dt class="notes__term">{{ note.term }}</dt>
        <dd class="notes__gloss">{{ note.gloss }}</dd>
      </div>
    </dl>
  </aside>
</template>

<style scoped>
.notes {
  position: fixed;
  right: max(1.25rem, calc(50% - var(--article-w) / 2 - var(--toc-w) - var(--toc-gap)));
  top: calc(var(--nav-h) + 2.8rem);
  z-index: 40;
  width: var(--toc-w);
  max-height: calc(100vh - var(--nav-h) - 3.6rem);
  overflow-y: auto;
  scrollbar-width: none;
  transition: opacity var(--dur-3) var(--ease), transform var(--dur-3) var(--ease);
}

.notes::-webkit-scrollbar {
  display: none;
}

.notes[data-hidden='true'] {
  opacity: 0;
  transform: translateY(-0.4rem);
  pointer-events: none;
}

.notes__label {
  margin: 0 0 1rem;
  color: var(--ink-mute);
  font-size: 0.6875rem;
  font-weight: 500;
  letter-spacing: 0.18em;
  text-transform: uppercase;
}

.notes__ctx {
  display: flex;
  align-items: baseline;
  gap: 0.45em;
  margin: 0;
  padding-bottom: 0.6rem;
  border-bottom: 1px solid var(--line);
  color: var(--ink-soft);
  font-family: var(--ff-mono);
  font-size: 0.66rem;
  letter-spacing: 0.1em;
  line-height: 1.4;
  text-transform: uppercase;
}

.notes__num {
  color: var(--ink-mute);
}

.notes__list {
  margin: 0.85rem 0 0;
  animation: notes-in var(--dur-2) var(--ease) both;
}

@keyframes notes-in {
  from {
    opacity: 0;
    transform: translateY(2px);
  }
  to {
    opacity: 1;
    transform: none;
  }
}

.notes__item + .notes__item {
  margin-top: 0.9rem;
}

.notes__term {
  margin: 0 0 0.16rem;
  color: var(--ink);
  font-size: var(--fs-micro);
  font-weight: 620;
  letter-spacing: -0.005em;
  line-height: 1.4;
}

.notes__gloss {
  margin: 0;
  color: var(--ink-soft);
  font-size: var(--fs-micro);
  line-height: 1.55;
  text-wrap: pretty;
}

@media (max-width: 1359px) {
  .notes {
    display: none;
  }
}

@media (prefers-reduced-motion: reduce) {
  .notes__list {
    animation: none;
  }
}
</style>
