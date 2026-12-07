<script setup>
/**
 * One demo clip. The poster is all that is fetched until the reader hovers
 * (mouse/pen) or taps (touch): only then is the MP4 address attached and
 * played. Leaving the clip pauses it and rewinds to the poster frame.
 */
import { nextTick, ref } from 'vue'

const props = defineProps({
  label: { type: String, required: true },
  clip: { type: String, required: true },
  ours: { type: Boolean, default: false },
  wide: { type: Boolean, default: false },
})

const videoEl = ref(null)
const loaded = ref(false)
const playing = ref(false)

const src = props.clip
const poster = props.clip.replace(/\.mp4$/i, '.jpg')

const ensureLoaded = async () => {
  if (loaded.value) return
  loaded.value = true
  await nextTick()
}

const play = async () => {
  await ensureLoaded()
  videoEl.value?.play().catch(() => {})
}

const pause = () => {
  const video = videoEl.value
  if (!video) return
  video.pause()
  try {
    video.currentTime = 0
  } catch {
    /* no seekable frame yet; staying paused is enough */
  }
}

const toggle = async () => {
  const video = videoEl.value
  if (!video) return
  if (video.paused) await play()
  else video.pause()
}

const onEnter = (event) => {
  if (event.pointerType !== 'mouse' && event.pointerType !== 'pen') return
  play()
}

const onLeave = (event) => {
  if (event.pointerType !== 'mouse' && event.pointerType !== 'pen') return
  pause()
}
</script>

<template>
  <p class="demo__name" :class="{ 'is-ours': ours }">
    <span class="demo__dot" aria-hidden="true"></span>{{ label }}
  </p>
  <div class="demo__media" :class="{ 'demo__media--wide': wide }">
    <video
      ref="videoEl"
      :src="loaded ? src : undefined"
      :poster="poster"
      muted
      loop
      playsinline
      preload="none"
      :aria-label="label"
      @pointerenter="onEnter"
      @pointerleave="onLeave"
      @click="toggle"
      @play="playing = true"
      @pause="playing = false"
    ></video>

    <span v-show="!playing" class="demo__cue" aria-hidden="true">
      <svg viewBox="0 0 24 24">
        <path d="M9 6.5v11l9-5.5-9-5.5Z" fill="currentColor" />
      </svg>
    </span>
  </div>
</template>
