<script setup>
/**
 * The contents column. Sticky on the left of the article on wide screens;
 * a compact, horizontally scrolling index pinned under the masthead on
 * narrow screens.
 */
import { nextTick, onBeforeUnmount, onMounted, ref, watch } from 'vue'

const props = defineProps({
  sections: { type: Array, required: true },
})

const active = ref(props.sections[0]?.id ?? '')
const tocEl = ref(null)

// On narrow screens the contents is a horizontal strip; keep the active
// entry in view as the reader scrolls.
watch(active, async (id) => {
  await nextTick()
  if (!window.matchMedia('(max-width: 1100px)').matches) return
  const link = tocEl.value?.querySelector(`a[href="#${id}"]`)
  if (link) tocEl.value.scrollTo({ left: Math.max(0, link.offsetLeft - 24), behavior: 'smooth' })
})

const onScroll = () => {
  const threshold = 140
  let current = props.sections[0]?.id ?? ''
  for (const section of props.sections) {
    const el = document.getElementById(section.id)
    if (el && el.getBoundingClientRect().top <= threshold) current = section.id
  }
  active.value = current
}

onMounted(() => {
  onScroll()
  window.addEventListener('scroll', onScroll, { passive: true })
})

onBeforeUnmount(() => {
  window.removeEventListener('scroll', onScroll)
})
</script>

<template>
  <aside ref="tocEl" class="toc" aria-label="Contents">
    <p class="toc__label">Contents</p>
    <nav class="toc__nav">
      <a
        v-for="(section, index) in sections"
        :key="section.id"
        :href="`#${section.id}`"
        class="toc__link"
        :class="{ 'is-active': active === section.id }"
      >
        <span class="toc__num">{{ String(index + 1).padStart(2, '0') }}</span>
        <span class="toc__name">{{ section.label }}</span>
      </a>
    </nav>
  </aside>
</template>

<style scoped>
.toc {
  position: sticky;
  top: calc(var(--nav-h) + 2.25rem);
  align-self: start;
}

.toc__label {
  margin: 0 0 0.85rem;
  color: var(--ink-mute);
  font-size: 0.6875rem;
  font-weight: 500;
  letter-spacing: 0.16em;
  text-transform: uppercase;
}

.toc__nav {
  display: flex;
  flex-direction: column;
}

.toc__link {
  display: flex;
  align-items: baseline;
  gap: 0.65rem;
  padding: 0.38rem 0 0.38rem 0.85rem;
  border-left: 1px solid var(--line);
  color: var(--ink-soft);
  font-size: 0.9rem;
  line-height: 1.45;
  transition: color var(--dur-2) var(--ease), border-color var(--dur-2) var(--ease);
}

.toc__link:hover {
  color: var(--ink);
  text-decoration: none;
}

.toc__link.is-active {
  border-left-color: var(--accent);
  color: var(--ink);
}

.toc__num {
  color: var(--ink-mute);
  font-size: 0.64rem;
  font-weight: 500;
  letter-spacing: 0.05em;
  font-variant-numeric: tabular-nums;
  transform: translateY(-1px);
}

.toc__link.is-active .toc__num {
  color: var(--accent);
}

@media (max-width: 1100px) {
  .toc {
    position: sticky;
    top: var(--nav-h);
    z-index: 90;
    display: flex;
    align-items: center;
    gap: 1rem;
    margin-bottom: 0.5rem;
    padding: 0.55rem 0;
    background: rgba(255, 255, 255, 0.94);
    -webkit-backdrop-filter: blur(10px);
    backdrop-filter: blur(10px);
    border-bottom: 1px solid var(--line);
    overflow-x: auto;
    scrollbar-width: none;
  }

  .toc::-webkit-scrollbar {
    display: none;
  }

  .toc__label {
    display: none;
  }

  .toc__nav {
    flex-direction: row;
    gap: 1.15rem;
  }

  .toc__link {
    padding: 0.2rem 0;
    border-left: 0;
    border-bottom: 1px solid transparent;
    white-space: nowrap;
    font-size: 0.82rem;
  }

  .toc__link.is-active {
    border-bottom-color: var(--accent);
  }
}
</style>
