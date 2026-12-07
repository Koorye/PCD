<script setup>
import { Swiper, SwiperSlide } from 'swiper/vue'
import { Autoplay, Pagination } from 'swiper/modules'
import 'swiper/css'
import 'swiper/css/pagination'
import DemoSlide from '../DemoSlide.vue'

const modules = [Autoplay, Pagination]

const reducedMotion =
  typeof window !== 'undefined' &&
  window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches
const autoplay = reducedMotion
  ? false
  : { delay: 5000, disableOnInteraction: false, pauseOnMouseEnter: true }

const seen = [
  { name: 'Baseline · Pick Coke Can', path: './videos/main/simpler/baseline/pick_coke_can.mp4' },
  { name: 'PCD · Pick Coke Can', path: './videos/main/simpler/pcd/cut_pick_coke_can.mp4' },
  { name: 'Baseline · Move Near', path: './videos/main/simpler/baseline/move_near.mp4' },
  { name: 'PCD · Move Near', path: './videos/main/simpler/pcd/cut_move_near.mp4' },
  { name: 'Baseline · Carrot Plate', path: './videos/main/simpler/baseline/carrot_plate.mp4' },
  { name: 'PCD · Carrot Plate', path: './videos/main/simpler/pcd/cut_carrot_plate.mp4' },
  { name: 'Baseline · Eggplant Basket', path: './videos/main/simpler/baseline/eggplant_basket.mp4' },
  { name: 'PCD · Eggplant Basket', path: './videos/main/simpler/pcd/cut_eggplant_basket.mp4' },
]

const unseen = [
  { name: 'Baseline · Brightness', path: './videos/factor/simpler/baseline/brightness.mp4' },
  { name: 'PCD · Brightness', path: './videos/factor/simpler/pcd/cut_brightness.mp4' },
  { name: 'Baseline · Spatial Relation', path: './videos/factor/simpler/baseline/spatial.mp4' },
  { name: 'PCD · Spatial Relation', path: './videos/factor/simpler/pcd/cut_spatial.mp4' },
  { name: 'Baseline · Texture 1', path: './videos/factor/simpler/baseline/texture.mp4' },
  { name: 'PCD · Texture 1', path: './videos/factor/simpler/pcd/cut_texture.mp4' },
  { name: 'Baseline · Texture 2', path: './videos/factor/simpler/baseline/texture2.mp4' },
  { name: 'PCD · Texture 2', path: './videos/factor/simpler/pcd/cut_texture2.mp4' },
]

const isOurs = (name) => name.startsWith('PCD')
</script>

<template>
  <div class="demo">
    <div class="subhead">
      <h3>SIMPLER <span class="subhead__part">· seen tasks</span></h3>
      <p class="subhead__meta">OpenVLA · Octo · π₀</p>
    </div>
    <Swiper
      class="demo__swiper"
      :modules="modules"
      :slides-per-view="1"
      :space-between="14"
      :breakpoints="{
        560: { slidesPerView: 2, slidesPerGroup: 2, spaceBetween: 16 },
        900: { slidesPerView: 4, slidesPerGroup: 2, spaceBetween: 18 },
      }"
      :loop="true"
      :speed="600"
      :autoplay="autoplay"
      :pagination="{ clickable: true }"
    >
      <SwiperSlide v-for="image in seen" :key="image.path">
        <DemoSlide :label="image.name" :clip="image.path" :ours="isOurs(image.name)" />
      </SwiperSlide>
    </Swiper>
  </div>

  <div class="demo">
    <div class="subhead">
      <h3>SIMPLER <span class="subhead__part">· unseen factors</span></h3>
      <p class="subhead__meta">OpenVLA · Octo · π₀</p>
    </div>
    <Swiper
      class="demo__swiper"
      :modules="modules"
      :slides-per-view="1"
      :space-between="14"
      :breakpoints="{
        560: { slidesPerView: 2, slidesPerGroup: 2, spaceBetween: 16 },
        900: { slidesPerView: 4, slidesPerGroup: 2, spaceBetween: 18 },
      }"
      :loop="true"
      :speed="600"
      :autoplay="autoplay"
      :pagination="{ clickable: true }"
    >
      <SwiperSlide v-for="image in unseen" :key="image.path">
        <DemoSlide :label="image.name" :clip="image.path" :ours="isOurs(image.name)" />
      </SwiperSlide>
    </Swiper>
  </div>
</template>
