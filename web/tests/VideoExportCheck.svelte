<script lang="ts">
  import {untrack} from 'svelte';
  import ProjectedCube from '../src/lib/ProjectedCube.svelte';
  import VideoExport from '../src/lib/VideoExport.svelte';
  import {projectedCubeAtFrame} from '../src/lib/projected-cube';
  import type {ExportClip} from '../src/lib/video-export-scene';
  import type {ExportMoveReplay} from '../src/lib/video-export-moves';
  import type {Quaternion} from '../src/lib/cube-motion';
  let {clip,onviewchange}:{clip:ExportClip;onviewchange:(view:Quaternion)=>void}=$props();
  let view=$state.raw<Quaternion>(untrack(()=>clip.view));
  let edited=$state.raw<ExportMoveReplay>(),exportOpen=$state(true);
  const timeline=$derived(edited?.timeline??clip.timeline);
  const steps=$derived(edited?.steps??clip.steps);
</script>
<div class="viewer-reference">
  <ProjectedCube pose={projectedCubeAtFrame(timeline,36)} sourceTimestamp={1.2} sourceFrame={36}
    {timeline} {steps} sourceFps={clip.fps} solved={true}
    onviewchange={value=>{view=value;onviewchange(value);}} />
</div>
<output aria-label="Current cube orientation">{view.map(v=>v.toFixed(4)).join(', ')}</output>
{#if exportOpen}
  <VideoExport clip={{...clip,view}} scramble="R" previewTime={.3} bind:edited
    onclose={()=>{edited=undefined;exportOpen=false;}} />
{/if}
<style>.viewer-reference{max-width:360px}</style>
