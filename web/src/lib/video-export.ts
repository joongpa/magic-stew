import {ExportScene} from './video-export-scene';
import type {ExportClip,ExportOptions} from './video-export-scene';
import {EXPORT_FPS,exportRange,rangeTime,rangeFrameDuration} from './video-export-layout';
import {ExportCubeAnimation} from './video-export-motion';

export interface ExportProgress {fraction:number;message:string}
const check=(signal?:AbortSignal)=>signal?.throwIfAborted();
const yieldUi=()=>new Promise<void>(resolve=>setTimeout(resolve,0));

/** Retain the decoder and renderer while preview controls play or scrub.
 * Footage decoding is capped at 30fps; cube motion is sampled on every paint. */
export async function openVideoExportPreview(clip:ExportClip,options:ExportOptions,canvas:HTMLCanvasElement,signal?:AbortSignal){
  const m=await import('mediabunny');check(signal);
  const input=new m.Input({source:new m.BlobSource(clip.file),formats:m.ALL_FORMATS});
  let scene:ExportScene|undefined;
  try {
    const track=await input.getPrimaryVideoTrack();
    if(!track||!await track.canDecode())throw Error('This browser cannot decode the selected video.');
    const audioTrack=await input.getPrimaryAudioTrack();check(signal);
    const duration=await input.computeDuration(audioTrack?[track,audioTrack]:[track]);check(signal);
    const videoDuration=await track.computeDuration();check(signal);
    exportRange(duration);
    const sink=new m.CanvasSink(track,{poolSize:2});
    scene=new ExportScene({...clip,duration},options);
    let disposed=false,revision=0,lastTick=-1,lastTime=-Infinity;
    let frame:Awaited<ReturnType<typeof sink.getCanvas>>=null;
    let animation=new ExportCubeAnimation(clip.timeline,clip.fps);
    let audioContext:AudioContext|undefined,audioEpoch=0;
    const nodes=new Set<AudioBufferSourceNode>();
    const stopAudio=()=>{
      audioEpoch++;
      for(const node of nodes){try{node.stop();}catch{}node.disconnect();}
      nodes.clear();
    };
    const dispose=()=>{
      if(disposed)return;disposed=true;revision++;stopAudio();
      void audioContext?.close().catch(()=>{});
      scene?.dispose();input.dispose();signal?.removeEventListener('abort',dispose);
    };
    signal?.addEventListener('abort',dispose,{once:true});
    return {
      duration,
      async draw(time:number){
        check(signal);if(disposed)return;
        const request=++revision;
        const at=Math.max(0,Math.min(duration-1e-7,time));
        const tick=Math.floor(at*Math.min(30,clip.fps)+1e-7);
        if(!frame||tick!==lastTick){
          const decoded=await sink.getCanvas(Math.min(at,Math.max(0,videoDuration-1e-7)))??frame??await sink.getCanvas(1/clip.fps);
          check(signal);if(disposed||request!==revision)return;
          if(!decoded)throw Error('No video frame is available at this time.');
          frame=decoded;lastTick=tick;
        }
        if(time<lastTime)animation=new ExportCubeAnimation(clip.timeline,clip.fps);
        lastTime=time;scene!.draw(canvas,frame.canvas,time,animation.sample(time));
      },
      startAudio(time:number,onerror:(error:unknown)=>void){
        stopAudio();if(!audioTrack||disposed)return;
        // Resume directly from the play-button gesture, before decoding.
        audioContext??=new AudioContext();const context=audioContext;
        const resumed=context.resume(),epoch=audioEpoch,began=performance.now();
        void (async()=>{
          await resumed;
          const audioSink=new m.AudioBufferSink(audioTrack);
          for await(const chunk of audioSink.buffers(time,duration)){
            if(disposed||epoch!==audioEpoch)return;
            while(chunk.timestamp-time-(performance.now()-began)/1000>.3){
              await new Promise(resolve=>setTimeout(resolve,20));
              if(disposed||epoch!==audioEpoch)return;
            }
            const playhead=time+(performance.now()-began)/1000;
            const offset=Math.max(0,playhead-chunk.timestamp);
            const audibleDuration=Math.min(chunk.buffer.duration,duration-chunk.timestamp)-offset;
            if(audibleDuration<=0)continue;
            const node=context.createBufferSource();node.buffer=chunk.buffer;node.connect(context.destination);
            nodes.add(node);node.onended=()=>{nodes.delete(node);node.disconnect();};
            node.start(context.currentTime+Math.max(0,chunk.timestamp-playhead),offset,audibleDuration);
          }
        })().catch(error=>{if(!disposed&&epoch===audioEpoch)onerror(error);});
      },
      stopAudio,dispose,
    };
  } catch(error){scene?.dispose();input.dispose();throw error;}
}
export type VideoExportPreview=Awaited<ReturnType<typeof openVideoExportPreview>>;

export async function exportVideo(clip:ExportClip,options:ExportOptions,onprogress:(value:ExportProgress)=>void,signal?:AbortSignal){
  const m=await import('mediabunny');check(signal);
  if(!clip.timeline.length||!clip.rows.length||!(clip.fps>0))throw Error('Finish reconstructing the video before exporting.');
  const input=new m.Input({source:new m.BlobSource(clip.file),formats:m.ALL_FORMATS});
  let scene:ExportScene|undefined,output:InstanceType<typeof m.Output>|undefined;
  let audioTask:Promise<void>|undefined,audioFailure:unknown;
  try {
    const track=await input.getPrimaryVideoTrack();
    if(!track||!await track.canDecode())throw Error('This browser cannot decode the selected video. Try an H.264 MP4.');
    const audioTrack=await input.getPrimaryAudioTrack();
    const duration=await input.computeDuration(audioTrack?[track,audioTrack]:[track]);
    const videoDuration=await track.computeDuration();
    const range=exportRange(duration),total=range.frames;check(signal);
    if(audioTrack&&!await audioTrack.canDecode())throw Error('This browser cannot read this video’s audio. Try an H.264/AAC MP4 or use another browser.');
    const sampleRate=audioTrack?await audioTrack.getSampleRate():48000;
    const channels=audioTrack?await audioTrack.getNumberOfChannels():2;
    scene=new ExportScene({...clip,duration},options);
    const {width,height}=scene.layout;
    const videoConfig={width,height,frameRate:EXPORT_FPS,bitrate:12_000_000};
    const audioConfig={sampleRate,numberOfChannels:channels,bitrate:192_000};
    const mp4=await m.canEncodeVideo('avc',videoConfig)&&(!audioTrack||await m.canEncodeAudio('aac',audioConfig));
    const videoCodec=mp4?'avc':await m.canEncodeVideo('vp9',videoConfig)?'vp9':'vp8';
    const audioCodec=mp4?'aac':'opus';
    if(!await m.canEncodeVideo(videoCodec,videoConfig)||audioTrack&&!await m.canEncodeAudio(audioCodec,audioConfig))
      throw Error('Video export is unavailable in this browser. Try a current Chrome, Edge, or Safari browser.');
    const target=new m.BufferTarget();
    output=new m.Output({format:mp4?new m.Mp4OutputFormat({fastStart:'in-memory'}):new m.WebMOutputFormat(),target});
    const canvas=document.createElement('canvas');canvas.width=width;canvas.height=height;
    const video=new m.CanvasSource(canvas,{codec:videoCodec,bitrate:12_000_000,keyFrameInterval:2});
    // Samples run at 60fps; do not snap a fractional final-frame duration.
    output.addVideoTrack(video);
    const audio=audioTrack?new m.AudioBufferSource({codec:audioCodec,bitrate:192_000}):undefined;
    if(audio)output.addAudioTrack(audio);
    check(signal);await output.start();
    // Feed audio and video concurrently so the muxer can interleave packets.
    // Capture audio errors immediately while video rendering yields to the UI.
    if(audio&&audioTrack)audioTask=(async()=>{
      const length=Math.round(duration*sampleRate);
      let writtenAudio=0;
      const sink=new m.AudioBufferSink(audioTrack);
      onprogress({fraction:0,message:'Preparing original audio…'});
      const silence=async(count:number)=>{
        while(count>0){
          check(signal);const size=Math.min(sampleRate,count);
          await audio.add(new AudioBuffer({length:size,numberOfChannels:channels,sampleRate}));
          writtenAudio+=size;count-=size;await yieldUi();
        }
      };
      for await(const chunk of sink.buffers(0,duration)){
        check(signal);
        const offset=Math.round(chunk.timestamp*sampleRate);
        await silence(Math.max(0,Math.min(length,offset)-writtenAudio));
        const from=Math.max(0,writtenAudio-offset),size=Math.min(chunk.buffer.length-from,length-writtenAudio);
        if(size<=0)continue;
        const buffer=new AudioBuffer({length:size,numberOfChannels:channels,sampleRate});
        for(let c=0;c<channels;c++)buffer.getChannelData(c).set(chunk.buffer.getChannelData(c).subarray(from,from+size));
        await audio.add(buffer);writtenAudio+=size;await yieldUi();
      }
      await silence(length-writtenAudio);
      audio.close();
    })().catch(error=>{audioFailure=error;});
    let written=0;
    {
      const sink=new m.CanvasSink(track,{poolSize:2}),animation=new ExportCubeAnimation(clip.timeline,clip.fps);
      // Decode at most 30 source frames/s, holding each for 2 output frames.
      // The cube receives a new, independent source-time sample on all 60 ticks.
      const ticks=2;
      function* times(){for(let i=0;i<total;i+=ticks)yield Math.min(rangeTime(range,i),Math.max(0,videoDuration-1e-7));}
      const iterator=sink.canvasesAtTimestamps(times());
      let lastFrame:Awaited<ReturnType<typeof sink.getCanvas>>=null;
      try {
        for(let i=0;i<total;){
          check(signal);if(audioFailure)throw audioFailure;
          const {value,done}=await iterator.next();
          const frame:Awaited<ReturnType<typeof sink.getCanvas>>=value??lastFrame??await sink.getCanvas(1/clip.fps);
          if(done||!frame)throw Error('A source frame could not be decoded. No partial video was saved.');
          lastFrame=frame;
          const hold=Math.min(ticks,total-i);
          for(let j=0;j<hold;j++,i++){
            check(signal);const time=rangeTime(range,i);
            scene.draw(canvas,frame.canvas,time,animation.sample(time));
            await video.add((written++)/EXPORT_FPS,rangeFrameDuration(range,i));
            if(written%12===0){onprogress({fraction:written/total*.98,message:`Rendering video · ${Math.round(written/total*100)}%`});await yieldUi();}
          }
        }
      } finally {await iterator.return();}
    }
    video.close();await audioTask;if(audioFailure)throw audioFailure;check(signal);
    onprogress({fraction:.99,message:'Finishing video…'});await output.finalize();check(signal);
    if(!target.buffer)throw Error('The video encoder did not produce a file.');
    let buffer=target.buffer;
    // Audio encoders emit complete codec packets and can pad the final packet.
    // Remux their timing (without another encode) when that extends the source.
    if(audio){
      const encoded=new m.Input({source:new m.BufferSource(buffer),formats:m.ALL_FORMATS});
      try {
        const sound=await encoded.getPrimaryAudioTrack();
        if(sound&&await sound.computeDuration()>duration+1e-6){
          const picture=(await encoded.getPrimaryVideoTrack())!;
          const trimmed=new m.BufferTarget();
          output=new m.Output({format:mp4?new m.Mp4OutputFormat({fastStart:'in-memory'}):new m.WebMOutputFormat(),target:trimmed});
          const videoPackets=new m.EncodedVideoPacketSource(videoCodec),audioPackets=new m.EncodedAudioPacketSource(audioCodec);
          output.addVideoTrack(videoPackets);output.addAudioTrack(audioPackets);await output.start();
          await Promise.all([
            (async()=>{
              const decoderConfig=(await picture.getDecoderConfig())!;
              for await(const packet of new m.EncodedPacketSink(picture).packets()){
                check(signal);await videoPackets.add(packet,{decoderConfig});
              }
              videoPackets.close();
            })(),
            (async()=>{
              const decoderConfig=(await sound.getDecoderConfig())!;
              for await(const packet of new m.EncodedPacketSink(sound).packets()){
                check(signal);if(packet.timestamp>=duration)break;
                await audioPackets.add(packet.clone({duration:Math.min(packet.duration,duration-packet.timestamp)}),{decoderConfig});
              }
              audioPackets.close();
            })(),
          ]);
          check(signal);await output.finalize();check(signal);
          if(!trimmed.buffer)throw Error('The video encoder did not produce a file.');
          buffer=trimmed.buffer;
        }
      } finally {encoded.dispose();}
    }
    const blob=new Blob([buffer],{type:mp4?'video/mp4':'video/webm'});
    onprogress({fraction:1,message:'Video ready'});
    return {blob,filename:`${clip.name.replace(/\.[^.]+$/,'').replace(/[^\p{L}\p{N}_-]+/gu,'-')||'cube-solve'}-${options.format}-60fps.${mp4?'mp4':'webm'}`};
  } catch(error){
    await output?.cancel().catch(()=>{});throw error;
  } finally {
    // Stop any audio decoder/encoder still awaiting backpressure after a
    // cancellation or video error before releasing the shared input.
    scene?.dispose();input.dispose();await audioTask;
  }
}
