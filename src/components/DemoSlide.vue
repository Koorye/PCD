<script setup>
/**
 * One demo clip: a muted MP4 that only starts loading and playing when the
 * slide is near the viewport. The poster keeps the carousel still before that,
 * and a click toggles playback (also the only way in under reduced motion).
 */
import { onBeforeUnmount, onMounted, ref } from 'vue'

const props = defineProps({
  label: { type: String, required: true },
  clip: { type: String, required: true },
  ours: { type: Boolean, default: false },
  wide: { type: Boolean, default: false },
})

const videoEl = ref(null)
const src = props.clip
const poster = props.clip.replace(/\.mp4$/i, '.jpg')
const reducedMotion =
  typeof window !== 'undefined' &&
  window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches

let observer = null

const play = () => {
  videoEl.value?.play().catch(() => {})
}

const pause = () => {
  const video = videoEl.value
  if (!video) return
  video.pause()
  try {
    video.currentTime = 0
  } catch {
    /* the frame is not seekable yet; leaving it paused is enough */
  }
}

const toggle = () => {
  const video = videoEl.value
  if (!video) return
  if (video.paused) play()
  else video.pause()
}

onMounted(() => {
  if (reducedMotion || typeof IntersectionObserver === 'undefined') return
  observer = new IntersectionObserver(
    ([entry]) => {
      if (entry.isIntersecting) play()
      else pause()
    },
    { rootMargin: '120px 0px', threshold: 0.15 },
  )
  observer.observe(videoEl.value)
})

onBeforeUnmount(() => {
  observer?.disconnect()
  observer = null
})
</script>

<template>
  <p class="demo__name" :class="{ 'is-ours': ours }">
    <span class="demo__dot" aria-hidden="true"></span>{{ label }}
  </p>
  <div class="demo__media" :class="{ 'demo__media--wide': wide }">
    <video
      ref="videoEl"
      :src="src"
      :poster="poster"
      muted
      loop
      playsinline
      preload="none"
      :aria-label="label"
      @click="toggle"
    ></video>
  </div>
</template>
