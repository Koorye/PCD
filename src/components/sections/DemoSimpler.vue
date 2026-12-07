<script setup>
import DemoViewer from '../DemoViewer.vue'

const seen = [
  {
    task: 'Pick Coke Can',
    baseline: './videos/main/simpler/baseline/pick_coke_can.mp4',
    ours: './videos/main/simpler/pcd/cut_pick_coke_can.mp4',
  },
  {
    task: 'Move Near',
    baseline: './videos/main/simpler/baseline/move_near.mp4',
    ours: './videos/main/simpler/pcd/cut_move_near.mp4',
  },
  {
    task: 'Carrot Plate',
    baseline: './videos/main/simpler/baseline/carrot_plate.mp4',
    ours: './videos/main/simpler/pcd/cut_carrot_plate.mp4',
  },
  {
    task: 'Eggplant Basket',
    baseline: './videos/main/simpler/baseline/eggplant_basket.mp4',
    ours: './videos/main/simpler/pcd/cut_eggplant_basket.mp4',
  },
]

const unseen = [
  {
    task: 'Brightness',
    baseline: './videos/factor/simpler/baseline/brightness.mp4',
    ours: './videos/factor/simpler/pcd/cut_brightness.mp4',
  },
  {
    task: 'Spatial Relation',
    baseline: './videos/factor/simpler/baseline/spatial.mp4',
    ours: './videos/factor/simpler/pcd/cut_spatial.mp4',
  },
  {
    task: 'Texture 1',
    baseline: './videos/factor/simpler/baseline/texture.mp4',
    ours: './videos/factor/simpler/pcd/cut_texture.mp4',
  },
  {
    task: 'Texture 2',
    baseline: './videos/factor/simpler/baseline/texture2.mp4',
    ours: './videos/factor/simpler/pcd/cut_texture2.mp4',
  },
]
</script>

<template>
  <DemoViewer
    title="SIMPLER"
    subtitle="seen tasks"
    meta="OpenVLA · Octo · π₀"
    :pairs="seen"
  />
  <DemoViewer
    title="SIMPLER"
    subtitle="unseen factors"
    meta="OpenVLA · Octo · π₀"
    :pairs="unseen"
  />
</template>
