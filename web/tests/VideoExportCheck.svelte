<script lang="ts">
  import {untrack} from 'svelte';
  import ProjectedCube from '../src/lib/ProjectedCube.svelte';
  import VideoExport from '../src/lib/VideoExport.svelte';
  import {projectedCubeAtFrame} from '../src/lib/projected-cube';
  import type {ExportClip} from '../src/lib/video-export-scene';
  import type {Quaternion} from '../src/lib/cube-motion';
  let {clip,onviewchange}:{clip:ExportClip;onviewchange:(view:Quaternion)=>void}=$props();
  let view=$state.raw<Quaternion>(untrack(()=>clip.view));
</script>
<div class="viewer-reference">
  <ProjectedCube pose={projectedCubeAtFrame(clip.timeline,36)} sourceTimestamp={1.2} sourceFrame={36}
    timeline={clip.timeline} steps={clip.steps} sourceFps={clip.fps} solved={true}
    onviewchange={value=>{view=value;onviewchange(value);}} />
</div>
<output aria-label="Current cube orientation">{view.map(v=>v.toFixed(4)).join(', ')}</output>
<VideoExport clip={{...clip,view}} previewTime={.3} onclose={()=>{}} />
<style>.viewer-reference{max-width:360px}</style>
