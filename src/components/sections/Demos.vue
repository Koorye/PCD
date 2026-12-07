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
      lede="Paired rollouts on real-world tasks and the SIMPLER benchmark — the same policy, with and without the PCD plugin."
    />
    <DemoReal />
    <DemoSimpler />
  </section>
</template>
