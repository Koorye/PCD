<script setup>
import experiment from '../mds/experiment_real.mdx'
const base = import.meta.env.BASE_URL
</script>

<template>
  <div class="exp">
    <div class="subhead">
      <h3>Real world</h3>
      <p class="subhead__meta">6 tasks · π₀</p>
    </div>

    <figure class="fig">
      <div class="fig__frame">
        <img :src="base + 'real_results.webp'" alt="Real-world success rates and time costs with and without PCD"
          width="2241" height="681" loading="lazy" decoding="async" />
      </div>
      <figcaption class="fig__cap">
        <span class="fig__label">Fig. 07</span>
        <div class="fig__text"><experiment /></div>
      </figcaption>
    </figure>
  </div>
</template>
