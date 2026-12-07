<script setup>
/**
 * One demo block: a scenario switcher over a single Baseline / +PCD pair.
 * The pair is the carousel unit, so every flip advances exactly two clips.
 * Hover pauses the cycle and plays the clip under the pointer; touch taps
 * toggle playback. Reduced motion disables the automatic cycle.
 */
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import DemoSlide from './DemoSlide.vue'

const props = defineProps({
  title: { type: String, required: true },
  subtitle: { type: String, required: true },
  meta: { type: String, default: '' },
  pairs: { type: Array, required: true },
})

const AUTO_MS = 6000
const reducedMotion =
  typeof window !== 'undefined' &&
  window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches

const index = ref(0)
const current = computed(() => props.pairs[index.value])
let timer = null

const fmt = (n) => String(n).padStart(2, '0')

const stop = () => {
  if (timer) {
    clearInterval(timer)
    timer = null
  }
}

const start = () => {
  stop()
  if (reducedMotion) return
  timer = setInterval(() => {
    index.value = (index.value + 1) % props.pairs.length
  }, AUTO_MS)
}

const select = (next) => {
  index.value = next
  start()
}

const pause = () => stop()
const resume = () => start()

const onFocusOut = (event) => {
  if (!event.currentTarget.contains(event.relatedTarget)) start()
}

onMounted(start)
onBeforeUnmount(stop)
</script>

<template>
  <div
    class="viewer"
    @mouseenter="pause"
    @mouseleave="resume"
    @focusin="pause"
    @focusout="onFocusOut"
  >
    <div class="subhead">
      <h3>{{ title }} <span class="subhead__part">· {{ subtitle }}</span></h3>
      <p class="subhead__meta">{{ meta }}</p>
    </div>

    <div class="viewer__bar">
      <div class="viewer__tabs" role="tablist" :aria-label="`${title} ${subtitle} scenarios`">
        <button
          v-for="(pair, i) in pairs"
          :key="pair.task"
          class="viewer__tab"
          :class="{ 'is-active': i === index }"
          type="button"
          role="tab"
          :aria-selected="i === index"
          @click="select(i)"
        >
          {{ pair.task }}
        </button>
      </div>
      <span class="viewer__count">{{ fmt(index + 1) }} / {{ fmt(pairs.length) }}</span>
    </div>

    <div :key="index" class="viewer__stage">
      <div class="viewer__clip">
        <DemoSlide label="Baseline" :clip="current.baseline" :wide="current.wide" />
      </div>
      <div class="viewer__clip">
        <DemoSlide label="+ PCD" :clip="current.ours" :wide="current.wide" ours />
      </div>
    </div>
  </div>
</template>

<style scoped>
.viewer {
  margin-top: 2.2rem;
}

.viewer__bar {
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 1rem;
  margin-bottom: 1rem;
  border-bottom: 1px solid var(--line);
}

.viewer__tabs {
  display: flex;
  flex-wrap: wrap;
  gap: 0.15rem 1.15rem;
}

.viewer__tab {
  padding: 0.42rem 0;
  border: 0;
  border-bottom: 2px solid transparent;
  background: none;
  color: var(--ink-mute);
  font-family: var(--ff-sans);
  font-size: 0.85rem;
  line-height: 1.4;
  cursor: pointer;
  transition: color var(--dur-2) var(--ease), border-color var(--dur-2) var(--ease);
}

.viewer__tab:hover {
  color: var(--ink);
}

.viewer__tab.is-active {
  color: var(--accent);
  border-bottom-color: var(--accent);
}

.viewer__count {
  flex-shrink: 0;
  color: var(--ink-mute);
  font-family: var(--ff-mono);
  font-size: 0.66rem;
  letter-spacing: 0.08em;
  white-space: nowrap;
}

.viewer__stage {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: clamp(0.9rem, 2vw, 1.5rem);
  align-items: start;
  animation: viewer-in var(--dur-2) var(--ease) both;
}

@keyframes viewer-in {
  from {
    opacity: 0;
    transform: translateY(3px);
  }
  to {
    opacity: 1;
    transform: none;
  }
}

.viewer__clip {
  min-width: 0;
}

@media (max-width: 700px) {
  .viewer__stage {
    grid-template-columns: minmax(0, 1fr);
    gap: 1rem;
  }

  .viewer__bar {
    align-items: flex-end;
  }

  .viewer__count {
    display: none;
  }
}

@media (prefers-reduced-motion: reduce) {
  .viewer__stage {
    animation: none;
  }
}
</style>
