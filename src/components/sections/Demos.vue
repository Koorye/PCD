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
      lede="Every scenario is shown as a Baseline / +PCD pair. Clips play automatically when they come into view; click a clip to pause it."
    />
    <DemoReal />
    <DemoSimpler />
  </section>
</template>
