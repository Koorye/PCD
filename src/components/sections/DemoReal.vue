<script setup>
import DemoViewer from '../DemoViewer.vue'

// Each entry is one comparison pair: the baseline clip and the PCD clip for
// the same task. The viewer advances one pair at a time.
const seen = [
  {
    task: 'Pick Ball',
    baseline: './videos/main/real/baseline/pick_ball_thumb.mp4',
    ours: './videos/main/real/pcd/pick_ball_thumb.mp4',
    wide: true,
  },
  {
    task: 'Move Near',
    baseline: './videos/main/real/baseline/move_near_thumb.mp4',
    ours: './videos/main/real/pcd/move_near_thumb.mp4',
    wide: true,
  },
  {
    task: 'Banana Plate',
    baseline: './videos/main/real/baseline/banana_plate_thumb.mp4',
    ours: './videos/main/real/pcd/banana_plate_thumb.mp4',
    wide: true,
  },
  {
    task: 'Stack Cube',
    baseline: './videos/main/real/baseline/stack_cube_thumb.mp4',
    ours: './videos/main/real/pcd/stack_cube_thumb.mp4',
    wide: true,
  },
]

const unseen = [
  {
    task: 'Distractors',
    baseline: './videos/factor/real/baseline/distractor_thumb.mp4',
    ours: './videos/factor/real/pcd/distractor_thumb.mp4',
    wide: true,
  },
  {
    task: 'Brightness',
    baseline: './videos/factor/real/baseline/brightness_thumb.mp4',
    ours: './videos/factor/real/pcd/brightness_thumb.mp4',
    wide: true,
  },
  {
    task: 'Spatial Relation',
    baseline: './videos/factor/real/baseline/spatial_thumb.mp4',
    ours: './videos/factor/real/pcd/spatial_thumb.mp4',
    wide: true,
  },
  {
    task: 'Table Texture',
    baseline: './videos/factor/real/baseline/texture_thumb.mp4',
    ours: './videos/factor/real/pcd/texture_thumb.mp4',
    wide: true,
  },
]
</script>

<template>
  <DemoViewer
    title="Real world"
    subtitle="seen tasks"
    meta="π₀ backbone"
    :pairs="seen"
  />
  <DemoViewer
    title="Real world"
    subtitle="unseen factors"
    meta="π₀ backbone"
    :pairs="unseen"
  />
</template>
