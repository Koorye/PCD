<script setup>
import { Swiper, SwiperSlide } from 'swiper/vue'
import { Pagination } from 'swiper/modules'
import 'swiper/css'
import 'swiper/css/pagination'

const modules = [Pagination]

const seen = [
  { name: 'Baseline · Pick Coke Can', path: './videos/main/simpler/baseline/pick_coke_can.gif' },
  { name: 'PCD · Pick Coke Can', path: './videos/main/simpler/pcd/cut_pick_coke_can.gif' },
  { name: 'Baseline · Move Near', path: './videos/main/simpler/baseline/move_near.gif' },
  { name: 'PCD · Move Near', path: './videos/main/simpler/pcd/cut_move_near.gif' },
  { name: 'Baseline · Carrot Plate', path: './videos/main/simpler/baseline/carrot_plate.gif' },
  { name: 'PCD · Carrot Plate', path: './videos/main/simpler/pcd/cut_carrot_plate.gif' },
  { name: 'Baseline · Eggplant Basket', path: './videos/main/simpler/baseline/eggplant_basket.gif' },
  { name: 'PCD · Eggplant Basket', path: './videos/main/simpler/pcd/cut_eggplant_basket.gif' },
]

const unseen = [
  { name: 'Baseline · Brightness', path: './videos/factor/simpler/baseline/brightness.gif' },
  { name: 'PCD · Brightness', path: './videos/factor/simpler/pcd/cut_brightness.gif' },
  { name: 'Baseline · Spatial Relation', path: './videos/factor/simpler/baseline/spatial.gif' },
  { name: 'PCD · Spatial Relation', path: './videos/factor/simpler/pcd/cut_spatial.gif' },
  { name: 'Baseline · Texture 1', path: './videos/factor/simpler/baseline/texture.gif' },
  { name: 'PCD · Texture 1', path: './videos/factor/simpler/pcd/cut_texture.gif' },
  { name: 'Baseline · Texture 2', path: './videos/factor/simpler/baseline/texture2.gif' },
  { name: 'PCD · Texture 2', path: './videos/factor/simpler/pcd/cut_texture2.gif' },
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
        <div class="demo__media">
          <img :src="image.path" :alt="image.name" loading="lazy" decoding="async" />
        </div>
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
        <div class="demo__media">
          <img :src="image.path" :alt="image.name" loading="lazy" decoding="async" />
        </div>
      </SwiperSlide>
    </Swiper>
  </div>
</template>
