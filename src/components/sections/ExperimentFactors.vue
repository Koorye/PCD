<script setup>
import experiment from '../mds/experiment_factors.mdx'
const base = import.meta.env.BASE_URL
</script>

<template>
  <div class="exp">
    <div class="subhead">
      <h3>Robustness</h3>
      <p class="subhead__meta">unseen factors</p>
    </div>

    <figure class="fig">
      <div class="fig__frame">
        <img :src="base + 'factors.webp'" alt="Success rates across spurious-correlation factors with and without PCD"
          width="1847" height="1113" loading="lazy" decoding="async" />
      </div>
      <figcaption class="fig__cap">
        <span class="fig__label">Fig. 08</span>
        <div class="fig__text"><experiment /></div>
      </figcaption>
    </figure>
  </div>
</template>
