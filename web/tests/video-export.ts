import {mount} from 'svelte';
import VideoExportCheck from './VideoExportCheck.svelte';
import '../src/style.css';
import {buildColorTimeline,stateAtFrame} from '../src/lib/cube-colors';
import {axisAngle,makeCubePose,multiply} from '../src/lib/cube-motion';
import {exportVideo,openVideoExportPreview} from '../src/lib/video-export';
import type {ExportClip} from '../src/lib/video-export-scene';
import type {FrameResult} from '../src/lib/detector';
import type {MoveStep} from '../src/lib/move-search-types';
import {exportLayout,exportSubject,unionBounds,footageCrop,footagePlacement} from '../src/lib/video-export-layout';
import type {Rect} from '../src/lib/video-export-layout';
import * as m from 'mediabunny';
// Keep the fixture loaded while checking the preview's renderer HMR boundary.
if(import.meta.hot)import.meta.hot.accept('../src/lib/video-export',()=>{});
const status=document.querySelector('#status')!,prepare=document.querySelector<HTMLButtonElement>('#prepare')!,check=document.querySelector<HTMLButtonElement>('#check')!;
const assert=(condition:unknown,message:string)=>{if(!condition)throw Error(message);};
function assertActiveMove(ctx:CanvasRenderingContext2D|OffscreenCanvasRenderingContext2D,box:Rect,index:number,message:string){
  const pitch=(box.width-48)/11;
  // Sample inside the highlight and clear of the move glyph.
  const x=Math.floor(box.x+24+(index+.8)*pitch),y=Math.floor(box.y+box.height*.64-16);
  const pixel=ctx.getImageData(x,y,1,1).data;
  assert([119,234,211].every((value,i)=>Math.abs(pixel[i]-value)<25),message);
}
let clip:ExportClip;
let sourceDuration=0;
prepare.onclick=async()=>{
  prepare.disabled=true;status.textContent='Creating local test video…';
  try {
    const avc=await m.canEncodeVideo('avc',{width:320,height:240,frameRate:30});
    const aac=await m.canEncodeAudio('aac',{numberOfChannels:1,sampleRate:48000});
    const mp4=avc&&aac,target=new m.BufferTarget();
    const output=new m.Output({format:mp4?new m.Mp4OutputFormat():new m.WebMOutputFormat(),target});
    const canvas=document.createElement('canvas');canvas.width=320;canvas.height=240;
    const video=new m.CanvasSource(canvas,{codec:mp4?'avc':'vp9',bitrate:500_000});
    const audio=new m.AudioBufferSource({codec:mp4?'aac':'opus',bitrate:96_000});
    output.addVideoTrack(video,{frameRate:30});output.addAudioTrack(audio);await output.start();
    // An audio tail beyond the last full video frame exercises exact original
    // duration rather than padding every output frame to 1/60 second.
    const buffer=new AudioBuffer({length:96240,sampleRate:48000,numberOfChannels:1});
    buffer.getChannelData(0).set(Float32Array.from({length:96240},(_,i)=>Math.sin(2*Math.PI*440*i/48000)*.15));
    const sound=audio.add(buffer).then(()=>audio.close());
    const ctx=canvas.getContext('2d')!;
    for(let i=0;i<60;i++){
      ctx.fillStyle='#334454';ctx.fillRect(0,0,320,240);
      const x=25+i*3;ctx.fillStyle='#ffd83d';ctx.fillRect(x,95,60,60);
      ctx.fillStyle='#236ee8';ctx.fillRect(x,155,30,30);ctx.fillStyle='#e83b3b';ctx.fillRect(x+30,155,30,30);
      await video.add(i/30,1/30);
    }
    video.close();await sound;await output.finalize();assert(target.buffer,'Source file missing');
    const original=new m.Input({source:new m.BlobSource(new Blob([target.buffer!])),formats:m.ALL_FORMATS});
    try {sourceDuration=await original.computeDuration();}finally {original.dispose();}
    const steps:MoveStep[]=[{frame_index:30,state_moves:["R'"],geometry_option_index:0}];
    const colors=buildColorTimeline('R',steps);
    const rows=Array.from({length:60},(_,i)=>({timestamp:i/30,result:{
      detections:[{classId:0,x:25+i*3,y:95,score:.9,presence:1,box:[0,0,0,0]}],
      cube:{box:[25+i*3,95,85+i*3,185],score:.9},inputCrop:undefined,
      transform:{sourceWidth:320,sourceHeight:240},
    } as FrameResult}));
    const camera=multiply(axisAngle([Math.PI-Math.asin(Math.sqrt(2/3)),0,0]),axisAngle([0,0,-Math.PI/4]));
    const rotated=multiply(camera,axisAngle([0,0,-Math.PI/2]));
    const timeline=rows.map<ExportClip['timeline'][number]>((_,i)=>({frame:i,pose:{rotation:i<24?camera:rotated,axis:0,
      angles:i>=27&&i<30?[0,0,(i-26)*20]:[0,0,0],state:stateAtFrame(colors,i,true)!}}));
    // Only the middle second was reconstructed. Its absolute clocks must stay
    // unchanged, while export derives its full duration from the source file.
    clip={file:new File([target.buffer!],`synthetic.${mp4?'mp4':'webm'}`),name:'Synthetic solve',duration:1,fps:30,
      rows:rows.filter(row=>row.timestamp>=.5&&row.timestamp<1.5),
      timeline:timeline.filter(row=>row.frame>=15&&row.frame<45),steps,view:[0,0,0,1]};
    const refresh=document.createElement('output');refresh.setAttribute('aria-label','Preview renderer refreshes');
    let refreshes=0;refresh.textContent='Preview renderer refreshes: 0';document.querySelector('#app')!.append(refresh);
    new MutationObserver(changes=>{
      for(const change of changes)if(change.target instanceof Element&&change.target.matches('.export-preview[aria-busy="false"]')){
        refresh.textContent=`Preview renderer refreshes: ${++refreshes}`;
      }
    }).observe(document.querySelector('#app')!,{subtree:true,attributes:true,attributeFilter:['aria-busy']});
    mount(VideoExportCheck,{target:document.querySelector('#app')!,props:{clip,onviewchange:view=>{clip={...clip,view};}}});
    check.disabled=false;status.textContent=`Preview ready. Full source: ${sourceDuration.toFixed(6)} seconds; reconstruction range: 0.5–1.5 seconds. Audio: 440 Hz.`;
  } catch(error){status.textContent=`FAIL: ${error}`;prepare.disabled=false;}
};
check.onclick=async()=>{
  check.disabled=true;const reports=[];
  try {
    for(const format of ['vertical','horizontal'] as const){
      const previewCanvas=document.createElement('canvas');
      const preview=await openVideoExportPreview(clip,{format,framing:'auto'},previewCanvas);
      try {
        const layout=exportLayout(format),f=layout.footage;
        const crop=footageCrop(320,240,f.width/f.height,unionBounds(clip.rows.map(row=>exportSubject(row.result)!)));
        const placed=footagePlacement(crop,f),scale=Math.min(f.width/crop.width,f.height/crop.height);
        for(const time of [0,.3,.5,1,1.5,sourceDuration]){
          await preview.draw(time);
          const sourceFrame=Math.min(59,Math.floor(Math.min(time,2-1e-7)*30+1e-7));
          const x=placed.x+(55+sourceFrame*3-crop.x)*scale,y=placed.y+(125-crop.y)*scale;
          const pixel=previewCanvas.getContext('2d')!.getImageData(Math.floor(x),Math.floor(y),1,1).data;
          assert([255,216,61].every((v,i)=>Math.abs(pixel[i]-v)<25),`${format} preview lost its fixed crop at ${time}s`);
        }
        const ctx=previewCanvas.getContext('2d')!;
        await preview.draw(.9);
        assertActiveMove(ctx,layout.moves,0,`${format} preview did not highlight the cube rotation`);
        await preview.draw(1.1);
        assertActiveMove(ctx,layout.moves,1,`${format} preview did not highlight the turn after the cube rotation`);
      } finally {preview.dispose();}
      const result=await exportVideo(clip,{format,framing:'auto'},p=>status.textContent=`${format}: ${p.message}`);
      const input=new m.Input({source:new m.BlobSource(result.blob),formats:m.ALL_FORMATS});
      try {
        const track=await input.getPrimaryVideoTrack(),sound=await input.getPrimaryAudioTrack();assert(track,'Missing video');assert(sound,'Missing audio');
        const metrics=await track!.computeFrameRateMetrics(),duration=await track!.computeDuration();
        assert(Math.abs(duration-sourceDuration)<.001,`Expected original ${sourceDuration} seconds, received ${duration}`);
        const audioDuration=await sound!.computeDuration();
        assert(Math.abs(audioDuration-sourceDuration)<.001,`Original audio duration changed: ${sourceDuration} to ${audioDuration}`);
        const expectedFrames=Math.ceil(sourceDuration*60-1e-7);
        const layout=exportLayout(format),probe=new OffscreenCanvas(layout.width,layout.height),pixels=probe.getContext('2d')!;
        const subject=unionBounds(clip.rows.map(row=>exportSubject(row.result)!));
        const crop=footageCrop(320,240,layout.footage.width/layout.footage.height,subject);
        const placed=footagePlacement(crop,layout.footage);
        let count=0;
        for await(const frame of new m.CanvasSink(track!).canvases()){
          assert(frame.canvas.width===(format==='vertical'?1080:1920),'Wrong width');
          assert(Math.abs(frame.timestamp-count/60)<.00001,'Source-time reconstruction shifted or output frame cadence changed');
          if(count===54||count===66){
            pixels.drawImage(frame.canvas,0,0);
            assertActiveMove(pixels,layout.moves,count===54?0:1,`${format} export did not highlight the expected move at ${frame.timestamp}s`);
          }
          if(count===0||count===60||count===expectedFrames-1){
            pixels.drawImage(frame.canvas,0,0);
            const f=layout.footage,scale=Math.min(f.width/crop.width,f.height/crop.height);
            const sx=placed.x-crop.x*scale,sy=placed.y-crop.y*scale;
            const scanY=Math.floor(sy+125*scale),sourceX=count===0?55:count===60?145:232;
            const sourcePixel=pixels.getImageData(Math.floor(sx+sourceX*scale),scanY,1,1).data;
            assert([255,216,61].every((v,i)=>Math.abs(sourcePixel[i]-v)<25),'Original lead-in or ending footage was trimmed or shifted');
            const scan=pixels.getImageData(f.x,scanY,f.width,1).data;
            let yellowWidth=0;
            for(let x=0;x<f.width;x++)if(scan[x*4]>200&&scan[x*4+1]>160&&scan[x*4+2]<110)yellowWidth++;
            // Two lossy encodes soften the color threshold at both cube edges.
            assert(Math.abs(yellowWidth-60*scale)<3*scale,`Centered footage did not scale to fill: ${format}, frame ${count}, width ${yellowWidth}, expected ${60*scale}`);
            const edge=pixels.getImageData(f.x+12,f.y+30,1,1).data;
            assert([51,68,84].every((v,i)=>Math.abs(edge[i]-v)<15),'Centered crop left empty space inside the footage panel');
            for(const [name,box] of Object.entries({cube:layout.cube,moves:layout.moves,chart:layout.chart})){
              const pixel=pixels.getImageData(box.x+8,Math.floor(box.y+box.height/2),1,1).data;
              assert([18,30,40].every((value,i)=>Math.abs(pixel[i]-value)<10),`${name} panel hidden at ${count===0?'clip start':'clip end'}`);
            }
          }
          count++;
        }
        assert(count===expectedFrames,`Expected ${expectedFrames} frames including the original fractional tail, received ${count}`);
        const firstSound=await new m.AudioBufferSink(sound!).getBuffer(.1);assert(firstSound,'Audio does not decode');
        reports.push({format,frames:count,fps:metrics.averageFrameRate,seconds:duration,bytes:result.blob.size,audio:true,fullOriginalVideo:true,previewCropThroughout:true,consistentCropAndScale:true,panelsVisibleAtStartAndEnd:true});
        const url=URL.createObjectURL(result.blob),video=document.createElement('video');video.controls=true;video.src=url;
        const link=document.createElement('a');link.textContent=`Download checked ${format} export`;link.href=url;link.download=result.filename;
        document.querySelector('#results')!.append(video,link);
      } finally {input.dispose();}
    }
    const abort=new AbortController();let canceled=false;
    try {await exportVideo(clip,{format:'vertical',framing:'full'},p=>{if(p.fraction>.05)abort.abort();},abort.signal);}catch{canceled=abort.signal.aborted;}
    assert(canceled,'Cancellation failed');
    status.textContent=`PASS\n${JSON.stringify({reports,cancellation:true},null,2)}`;
  } catch(error){status.textContent=`FAIL: ${error}\n${JSON.stringify(reports,null,2)}`;}
  finally {check.disabled=false;}
};
