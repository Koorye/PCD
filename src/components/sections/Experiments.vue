<script setup>
import SectionHead from '../SectionHead.vue'
import ExperimentSimpler from './ExperimentSimpler.vue'
import ExperimentReal from './ExperimentReal.vue'
import ExperimentFactors from './ExperimentFactors.vue'
</script>

<template>
  <section id="experiments" class="sec">
    <SectionHead
      index="06"
      kicker="Experiments"
      title="What the plugin buys, and where"
      lede="Three policy backbones, nine simulated tasks and six real-world tasks — consistently better, at the cost of inference time."
    />
    <ExperimentSimpler />
    <ExperimentReal />
    <ExperimentFactors />
  </section>
</template>
