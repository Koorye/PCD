<script setup>
// public assets are addressed through BASE_URL so the page also works
// when it is deployed under a repository sub-path such as /PCD/.
const videoSrc = import.meta.env.BASE_URL + 'videos/overview.mp4'
</script>

<template>
  <figure class="fig fig--film">
    <div class="fig__frame">
      <video
        :src="videoSrc"
        autoplay
        controls
        loop
        muted
        playsinline
        preload="metadata"
        aria-label="Overview of Policy Contrastive Decoding"
      ></video>
    </div>
    <figcaption class="fig__cap">
      <span class="fig__label">Film</span>
      <span class="fig__text">
        PCD contrasts action distributions from the original and the object-masked
        observation at test time — no fine-tuning, no access to model weights.
      </span>
    </figcaption>
  </figure>
</template>

<style scoped>
video {
  aspect-ratio: 16 / 9;
  width: 100%;
  display: block;
  background: #0e1822;
}
</style>
