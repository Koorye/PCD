<script setup>
import SiteNav from './components/SiteNav.vue'
import Hero from './components/Hero.vue'
import SiteToc from './components/SiteToc.vue'
import Demos from './components/sections/Demos.vue'
import Poster from './components/sections/Poster.vue'
import Abstract from './components/sections/Abstract.vue'
import Motivation from './components/sections/Motivation.vue'
import Method from './components/sections/Method.vue'
import Experiments from './components/sections/Experiments.vue'
import Citation from './components/sections/Citation.vue'
import Footer from './components/sections/Footer.vue'
import BackTop from './components/BackTop.vue'

const sections = [
  { id: 'demos', label: 'Demonstrations' },
  { id: 'poster', label: 'Poster' },
  { id: 'abstract', label: 'Abstract' },
  { id: 'motivation', label: 'Motivation' },
  { id: 'method', label: 'Method' },
  { id: 'experiments', label: 'Experiments' },
  { id: 'citation', label: 'BibTeX' },
]
</script>

<template>
  <SiteNav project="PCD" venue="ICLR 2026" />

  <main>
    <Hero />

    <div class="shell doc">
      <SiteToc :sections="sections" />
      <div class="doc__body">
        <Demos />
        <Poster />
        <Abstract />
        <Motivation />
        <Method />
        <Experiments />
        <Citation />
      </div>
    </div>
  </main>

  <Footer />
  <BackTop />
</template>
