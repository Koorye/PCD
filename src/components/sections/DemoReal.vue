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

// Paired rollouts: each baseline frame is followed by the PCD frame
// for the same task. The thumbnails live in public/videos/.
const seen = [
  { name: 'Baseline · Pick Ball', path: './videos/main/real/baseline/pick_ball_thumb.mp4' },
  { name: 'PCD · Pick Ball', path: './videos/main/real/pcd/pick_ball_thumb.mp4' },
  { name: 'Baseline · Move Near', path: './videos/main/real/baseline/move_near_thumb.mp4' },
  { name: 'PCD · Move Near', path: './videos/main/real/pcd/move_near_thumb.mp4' },
  { name: 'Baseline · Banana Plate', path: './videos/main/real/baseline/banana_plate_thumb.mp4' },
  { name: 'PCD · Banana Plate', path: './videos/main/real/pcd/banana_plate_thumb.mp4' },
  { name: 'Baseline · Stack Cube', path: './videos/main/real/baseline/stack_cube_thumb.mp4' },
  { name: 'PCD · Stack Cube', path: './videos/main/real/pcd/stack_cube_thumb.mp4' },
]

const unseen = [
  { name: 'Baseline · Distractors', path: './videos/factor/real/baseline/distractor_thumb.mp4' },
  { name: 'PCD · Distractors', path: './videos/factor/real/pcd/distractor_thumb.mp4' },
  { name: 'Baseline · Brightness', path: './videos/factor/real/baseline/brightness_thumb.mp4' },
  { name: 'PCD · Brightness', path: './videos/factor/real/pcd/brightness_thumb.mp4' },
  { name: 'Baseline · Spatial Relation', path: './videos/factor/real/baseline/spatial_thumb.mp4' },
  { name: 'PCD · Spatial Relation', path: './videos/factor/real/pcd/spatial_thumb.mp4' },
  { name: 'Baseline · Table Texture', path: './videos/factor/real/baseline/texture_thumb.mp4' },
  { name: 'PCD · Table Texture', path: './videos/factor/real/pcd/texture_thumb.mp4' },
]

const isOurs = (name) => name.startsWith('PCD')
</script>

<template>
  <div class="demo">
    <div class="subhead">
      <h3>Real world <span class="subhead__part">· seen tasks</span></h3>
      <p class="subhead__meta">π₀ backbone</p>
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
        <DemoSlide :label="image.name" :clip="image.path" :ours="isOurs(image.name)" wide />
      </SwiperSlide>
    </Swiper>
  </div>

  <div class="demo">
    <div class="subhead">
      <h3>Real world <span class="subhead__part">· unseen factors</span></h3>
      <p class="subhead__meta">π₀ backbone</p>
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
        <DemoSlide :label="image.name" :clip="image.path" :ours="isOurs(image.name)" wide />
      </SwiperSlide>
    </Swiper>
  </div>
</template>
