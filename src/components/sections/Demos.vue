<script setup>
import SectionHead from '../SectionHead.vue'
import DemoReal from './DemoReal.vue'
import DemoSimpler from './DemoSimpler.vue'
</script>

<template>
  <section id="demos" class="sec">
    <SectionHead
      index="01"
      kicker="Demonstrations"
      title="What PCD changes on the robot"
      lede="Baseline and PCD for the same scenario, paired. The pair advances every six seconds; hover or tap a clip to play it, or pick a scenario above."
    />
    <DemoReal />
    <DemoSimpler />
  </section>
</template>
