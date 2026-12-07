<script setup>
import { Swiper, SwiperSlide } from 'swiper/vue'
import { Pagination } from 'swiper/modules'
import 'swiper/css'
import 'swiper/css/pagination'

const modules = [Pagination]

// Paired rollouts: each baseline frame is followed by the PCD frame
// for the same task. The thumbnails live in public/videos/.
const seen = [
  { name: 'Baseline · Pick Ball', path: './videos/main/real/baseline/pick_ball_thumb.gif' },
  { name: 'PCD · Pick Ball', path: './videos/main/real/pcd/pick_ball_thumb.gif' },
  { name: 'Baseline · Move Near', path: './videos/main/real/baseline/move_near_thumb.gif' },
  { name: 'PCD · Move Near', path: './videos/main/real/pcd/move_near_thumb.gif' },
  { name: 'Baseline · Banana Plate', path: './videos/main/real/baseline/banana_plate_thumb.gif' },
  { name: 'PCD · Banana Plate', path: './videos/main/real/pcd/banana_plate_thumb.gif' },
  { name: 'Baseline · Stack Cube', path: './videos/main/real/baseline/stack_cube_thumb.gif' },
  { name: 'PCD · Stack Cube', path: './videos/main/real/pcd/stack_cube_thumb.gif' },
]

const unseen = [
  { name: 'Baseline · Distractors', path: './videos/factor/real/baseline/distractor_thumb.gif' },
  { name: 'PCD · Distractors', path: './videos/factor/real/pcd/distractor_thumb.gif' },
  { name: 'Baseline · Brightness', path: './videos/factor/real/baseline/brightness_thumb.gif' },
  { name: 'PCD · Brightness', path: './videos/factor/real/pcd/brightness_thumb.gif' },
  { name: 'Baseline · Spatial Relation', path: './videos/factor/real/baseline/spatial_thumb.gif' },
  { name: 'PCD · Spatial Relation', path: './videos/factor/real/pcd/spatial_thumb.gif' },
  { name: 'Baseline · Table Texture', path: './videos/factor/real/baseline/texture_thumb.gif' },
  { name: 'PCD · Table Texture', path: './videos/factor/real/pcd/texture_thumb.gif' },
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
        560: { slidesPerView: 2, spaceBetween: 16 },
        900: { slidesPerView: 4, spaceBetween: 18 },
      }"
      :loop="true"
      :speed="600"
      :pagination="{ clickable: true }"
    >
      <SwiperSlide v-for="image in seen" :key="image.path">
        <p class="demo__name" :class="{ 'is-ours': isOurs(image.name) }">
          <span class="demo__dot" aria-hidden="true"></span>{{ image.name }}
        </p>
        <div class="demo__media demo__media--wide">
          <img :src="image.path" :alt="image.name" loading="lazy" decoding="async" />
        </div>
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
        560: { slidesPerView: 2, spaceBetween: 16 },
        900: { slidesPerView: 4, spaceBetween: 18 },
      }"
      :loop="true"
      :speed="600"
      :pagination="{ clickable: true }"
    >
      <SwiperSlide v-for="image in unseen" :key="image.path">
        <p class="demo__name" :class="{ 'is-ours': isOurs(image.name) }">
          <span class="demo__dot" aria-hidden="true"></span>{{ image.name }}
        </p>
        <div class="demo__media demo__media--wide">
          <img :src="image.path" :alt="image.name" loading="lazy" decoding="async" />
        </div>
      </SwiperSlide>
    </Swiper>
  </div>
</template>
