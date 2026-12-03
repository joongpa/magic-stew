<script lang="ts">
  import {onDestroy,untrack} from 'svelte';
  import {DEFAULT_EXPORT_OPTIONS} from './video-export-scene';
  import type {ExportClip,ExportOptions} from './video-export-scene';
  import type {ExportProgress,VideoExportPreview} from './video-export';
  import {formatExportMoves,withEditedExportMoves} from './video-export-moves';
  import type {ExportMoveReplay} from './video-export-moves';
  let {clip,scramble,previewTime,onclose,edited=$bindable()}:
    {clip:ExportClip;scramble:string;previewTime:number;onclose:()=>void;edited?:ExportMoveReplay}=$props();
  let options=$state<ExportOptions>({...DEFAULT_EXPORT_OPTIONS});
  let canvas:HTMLCanvasElement;
  let busy=$state(false),previewBusy=$state(false),error=$state('');
  let position=$state(untrack(()=>Math.max(0,Math.min(clip.duration,previewTime))));
  let previewDuration=$state(untrack(()=>clip.duration));
  const originalMoves=$derived(formatExportMoves(clip.steps,clip.fps));
  let draft=$state<string>(),appliedDraft=$state<string>(),moveError=$state('');
  const hasDraft=$derived(draft!==undefined&&draft!==(appliedDraft??originalMoves));
  const exportClip=$derived(edited?{...clip,...edited}:clip);
  let playing=$state(false),player=$state.raw<VideoExportPreview>();
  let previewRevision=$state(0),mounted=true;
  let rendererModule:typeof import('./video-export')|undefined;
  // The retained decoder/scene must also refresh when Vite replaces the
  // renderer. Otherwise an open preview can keep the previous crop behavior.
  if(import.meta.hot)import.meta.hot.accept('./video-export',module=>{
    if(mounted&&module){rendererModule=module as unknown as typeof import('./video-export');previewRevision++;}
  });
  let previewAnimation=0,previewRun=0;
  let progress=$state<ExportProgress>({fraction:0,message:''});
  let download=$state<{url:string;filename:string}>();
  let controller:AbortController|undefined,previewController:AbortController|undefined;
  function clearDownload(){if(download)URL.revokeObjectURL(download.url);download=undefined;}
  function applyMoves(){
    if(draft===undefined)return;
    try {
      const corrected=withEditedExportMoves(clip,scramble,draft,previewDuration);
      edited=corrected===clip?undefined:{steps:corrected.steps,timeline:corrected.timeline};
      appliedDraft=draft;moveError='';clearDownload();progress={fraction:0,message:''};
    } catch(cause){moveError=cause instanceof Error?cause.message:String(cause);}
  }
  function resetMoves(){
    if(edited){clearDownload();progress={fraction:0,message:''};}
    edited=undefined;draft=undefined;appliedDraft=undefined;moveError='';
  }
  function pausePreview(){previewRun++;cancelAnimationFrame(previewAnimation);playing=false;player?.stopAudio();}
  function togglePreview(){
    if(playing){pausePreview();return;}
    if(!player)return;
    const current=player,start=position>=previewDuration?0:position,began=performance.now(),run=++previewRun;
    position=start;playing=true;error='';
    current.startAudio(start,cause=>{if(run===previewRun){pausePreview();error=String(cause);}});
    const tick=async()=>{
      if(run!==previewRun)return;
      const time=Math.min(previewDuration,start+(performance.now()-began)/1000);
      try {await current.draw(time);}
      catch(cause){if(run===previewRun){pausePreview();error=cause instanceof Error?cause.message:String(cause);}return;}
      if(run!==previewRun)return;
      position=time;
      if(time>=previewDuration){pausePreview();return;}
      previewAnimation=requestAnimationFrame(()=>{void tick();});
    };
    previewAnimation=requestAnimationFrame(()=>{void tick();});
  }
  async function seekPreview(time:number){
    pausePreview();position=Math.max(0,Math.min(previewDuration,time));
    try {await player?.draw(position);}
    catch(cause){if(!(cause instanceof DOMException&&cause.name==='AbortError'))error=String(cause);}
  }
  $effect(()=>{
    void previewRevision;
    const selected={...options},source=exportClip,target=canvas;
    if(!target)return;
    untrack(pausePreview);
    const time=untrack(()=>Math.max(0,position));position=time;
    const request=new AbortController();previewController?.abort();previewController=request;
    let ready:VideoExportPreview|undefined;
    previewBusy=true;error='';
    void (rendererModule?Promise.resolve(rendererModule):import('./video-export')).then(m=>m.openVideoExportPreview(source,selected,target,request.signal))
      .then(value=>{if(request.signal.aborted){value.dispose();return;}ready=value;player=value;previewDuration=value.duration;position=Math.min(time,value.duration);return value.draw(position);})
      .catch(cause=>{if(!request.signal.aborted)error=cause instanceof Error?cause.message:String(cause);})
      .finally(()=>{if(!request.signal.aborted)previewBusy=false;});
    return()=>{request.abort();ready?.dispose();untrack(()=>{if(player===ready)player=undefined;});};
  });
  async function render(){
    if(busy||previewBusy||hasDraft)return;
    const source=exportClip;
    pausePreview();busy=true;error='';clearDownload();controller=new AbortController();
    progress={fraction:0,message:'Preparing export…'};
    try {
      const {exportVideo}=rendererModule??await import('./video-export');
      const result=await exportVideo(source,{...options},value=>progress=value,controller.signal);
      download={url:URL.createObjectURL(result.blob),filename:result.filename};
      const link=document.createElement('a');link.href=download.url;link.download=download.filename;link.click();
    } catch(cause){
      if(controller.signal.aborted)progress={fraction:0,message:'Export canceled'};
      else error=cause instanceof Error?cause.message:String(cause);
    } finally {busy=false;}
  }
  function close(){pausePreview();controller?.abort();onclose();}
  onDestroy(()=>{mounted=false;pausePreview();controller?.abort();previewController?.abort();player?.dispose();clearDownload();});
</script>

<section class="video-export" aria-label="Video export">
  <div class="export-heading"><div><h2>Export your solve</h2></div>
    <button class="small subtle" onclick={close} aria-label="Close video export">Close</button></div>
  <div class="export-content">
    <div class="export-preview-window">
      <div class="export-preview" class:horizontal={options.format==='horizontal'} aria-busy={previewBusy}>
        <canvas bind:this={canvas} aria-label="Video export preview"></canvas>
        {#if previewBusy}<span class="preview-loading">Updating preview…</span>{/if}
      </div>
      <div class="preview-controls" role="group" aria-label="Export preview playback">
        <button class="small" onclick={togglePreview} disabled={busy||previewBusy||!player} aria-label={playing?'Pause preview':'Play preview'}>{playing?'Pause':'Play'}</button>
        <span>{position.toFixed(1)}s</span>
        <input type="range" aria-label="Export preview position" min={0} max={previewDuration} step={1/60} value={position}
          disabled={busy||previewBusy||!player} oninput={event=>{void seekPreview(Number(event.currentTarget.value));}} />
        <span>{previewDuration.toFixed(1)}s</span>
      </div>
    </div>
    <div class="export-settings">
      <fieldset disabled={busy}>
        <legend>Video layout</legend>
        <div class="format-options">
          <label class:selected={options.format==='vertical'}><input type="radio" name="export-format" value="vertical" bind:group={options.format} />Vertical <span>9:16 · 1080 × 1920</span></label>
          <label class:selected={options.format==='horizontal'}><input type="radio" name="export-format" value="horizontal" bind:group={options.format} />Horizontal <span>16:9 · 1920 × 1080</span></label>
        </div>
        <label class="export-field">Footage framing<select bind:value={options.framing}>
          <option value="auto">Keep the cube centered</option><option value="full">Show the whole frame</option>
        </select></label>
      </fieldset>
      <details class="export-move-editor">
        <summary>Edit reconstruction moves{edited?' · Edited':''}</summary>
        <fieldset disabled={busy}>
          <label class="export-field">Timestamp and moves
            <textarea rows="8" spellcheck="false" autocapitalize="off" aria-describedby="export-move-help"
              value={draft??originalMoves} oninput={event=>{draft=event.currentTarget.value;moveError='';}}></textarea>
          </label>
          <p class="export-hint" id="export-move-help">Enter source-video seconds followed by moves in scramble notation, one line per timestamp. Apply edits to update the projected cube and export preview. Closing the export panel discards the edits.</p>
          {#if moveError}<p class="export-error" role="alert">{moveError}</p>{/if}
          <div class="export-actions">
            <button class="small" onclick={applyMoves} disabled={!hasDraft||previewBusy}>Apply edits</button>
            <button class="small subtle" onclick={resetMoves} disabled={!hasDraft&&!edited}>Reset moves</button>
          </div>
        </fieldset>
      </details>
      <p class="export-hint">Your video stays on this device.</p>
      {#if busy || progress.message}<div class="export-progress" role="status" aria-live="polite">
        {#if busy}<progress max="1" value={progress.fraction} aria-label="Video export progress"></progress>{/if}
        <span>{progress.message}</span></div>{/if}
      {#if error}<p class="export-error" role="alert">{error}</p>{/if}
      <div class="export-actions">
        {#if busy}<button class="small" onclick={()=>controller?.abort()}>Cancel export</button>
        {:else}<button class="primary" onclick={render} disabled={previewBusy||hasDraft}>Export video</button>{/if}
        {#if download}<a class="download-video" href={download.url} download={download.filename}>Download video</a>{/if}
      </div>
    </div>
  </div>
</section>

<style>
  .video-export{margin:1rem 0;padding:1.25rem;border:1px solid #293e4b;border-radius:18px;background:#101922;color:#f2f6f8}
  .export-heading{display:flex;justify-content:space-between;align-items:start;gap:1rem;margin-bottom:1.25rem}
  h2{font-size:1.2rem;margin:0 0 .35rem}
  .export-content{display:grid;grid-template-columns:minmax(0,1fr) minmax(260px,1fr);gap:1.5rem;align-items:start}
  .export-preview-window{min-width:0}.export-preview{position:relative;margin-inline:auto;width:100%;max-width:300px;background:#0b1219;border-radius:10px;overflow:hidden;aspect-ratio:9/16}
  .export-preview.horizontal{max-width:100%;aspect-ratio:16/9}.export-preview canvas{display:block;width:100%;height:100%;object-fit:contain}
  .preview-loading{position:absolute;bottom:1rem;left:1rem;background:#121e28;padding:.4rem .6rem;font-size:.875rem;border-radius:8px}
  .preview-controls{display:flex;align-items:center;gap:.5rem;margin-top:.75rem;font-size:.875rem;color:#b3c4d0}.preview-controls input{flex:1;min-width:24px;accent-color:#77ead3}.preview-controls button{min-width:65px;min-height:40px}.preview-controls span{white-space:nowrap}
  fieldset{margin:0;padding:0;border:0;min-width:0}legend{font-weight:650;margin-bottom:.75rem}
  .format-options{display:grid;grid-template-columns:1fr 1fr;gap:.5rem;margin-bottom:1.25rem}
  .format-options label{display:flex;flex-wrap:wrap;align-items:center;gap:.4rem;padding:.75rem;border:1px solid #435766;border-radius:10px;cursor:pointer}
  .format-options .selected{border-color:#77ead3;background:#18312f}.format-options span{display:block;width:100%;font-size:.875rem;color:#b3c4d0}
  .export-field{display:flex;flex-direction:column;gap:.4rem;margin-bottom:1rem;font-size:.95rem}
  .export-move-editor{border-block-start:1px solid #293e4b;padding:.85rem 0 .5rem}
  .export-move-editor summary{cursor:pointer;font-weight:650}
  .export-move-editor fieldset{margin-top:.75rem}
  textarea{width:100%;box-sizing:border-box;resize:vertical;background:#0b1219;color:#f2f6f8;border:1px solid #435766;border-radius:8px;padding:.65rem;font:inherit;font-family:monospace}
  select{width:100%;background:#0b1219;color:#f2f6f8;border:1px solid #435766;border-radius:8px;padding:.65rem 2rem .65rem .65rem;font:inherit;min-height:42px;appearance:none;background-image:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 12 8'%3E%3Cpath d='m1 1 5 5 5-5' fill='none' stroke='%23b3c4d0' stroke-width='1.5'/%3E%3C/svg%3E");background-repeat:no-repeat;background-position:right .7rem center;background-size:12px}
  .format-options input{accent-color:#77ead3}
  .export-hint{font-size:.875rem;line-height:1.5;color:#b3c4d0;margin:.5rem 0 1rem}
  .export-actions{display:flex;flex-wrap:wrap;align-items:center;gap:1rem;margin-top:1rem}.download-video{color:#77ead3}
  .export-error{color:#ffb5ac;font-size:.95rem;line-height:1.4}.export-progress{display:grid;gap:.5rem;font-size:.95rem}progress{width:100%;accent-color:#77ead3}
  @media(max-width:720px){.export-content{grid-template-columns:1fr}.export-preview{max-width:240px}.export-preview.horizontal{max-width:100%}}
</style>
