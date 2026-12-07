<script setup>
import abstract from '../mds/abstract.mdx'
import SectionHead from '../SectionHead.vue'
</script>

<template>
  <section id="abstract" class="sec">
    <SectionHead index="03" kicker="Abstract" title="Abstract" />
    <div class="prose prose--lead">
      <abstract />
    </div>
  </section>
</template>

<style scoped>
.prose--lead :deep(p:first-of-type) {
  color: var(--ink);
  font-size: var(--fs-lead);
  line-height: 1.65;
}
</style>
