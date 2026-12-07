<script setup>
import experiment from '../mds/experiment_simpler.mdx'
const base = import.meta.env.BASE_URL
</script>

<template>
  <div class="exp">
    <div class="subhead">
      <h3>SIMPLER simulation</h3>
      <p class="subhead__meta">9 tasks · 3 policies</p>
    </div>

    <figure class="fig">
      <div class="fig__frame">
        <img :src="base + 'simpler_results.webp'" alt="SIMPLER success rates for OpenVLA, Octo and pi-zero with and without PCD"
          width="2041" height="615" loading="lazy" decoding="async" />
      </div>
      <figcaption class="fig__cap">
        <span class="fig__label">Fig. 06</span>
        <div class="fig__text"><experiment /></div>
      </figcaption>
    </figure>
  </div>
</template>
