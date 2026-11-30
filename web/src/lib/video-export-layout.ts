import type {FrameResult} from './detector';

export type ExportFormat='vertical'|'horizontal';
export interface Rect {x:number;y:number;width:number;height:number}
export interface ExportLayout {width:number;height:number;footage:Rect;cube:Rect;moves:Rect;chart:Rect}
export const EXPORT_FPS=60;
export function exportLayout(format:ExportFormat):ExportLayout {
  return format==='vertical'
    ? {width:1080,height:1920,footage:{x:0,y:0,width:1080,height:1080},
      cube:{x:28,y:1100,width:500,height:610},chart:{x:552,y:1100,width:500,height:610},
      moves:{x:28,y:1730,width:1024,height:162}}
    : {width:1920,height:1080,footage:{x:24,y:24,width:1260,height:846},
      cube:{x:1308,y:24,width:588,height:588},
      moves:{x:24,y:894,width:1260,height:162},chart:{x:1308,y:636,width:588,height:420}};
}
const clamp=(v:number,lo:number,hi:number)=>Math.max(lo,Math.min(hi,v));
export function unionBounds(rects:readonly Rect[]):Rect|undefined {
  const valid=rects.filter(r=>Object.values(r).every(Number.isFinite)&&r.width>0&&r.height>0);
  if(!valid.length)return;
  const x=Math.min(...valid.map(r=>r.x)),y=Math.min(...valid.map(r=>r.y));
  return {x,y,width:Math.max(...valid.map(r=>r.x+r.width))-x,height:Math.max(...valid.map(r=>r.y+r.height))-y};
}
/** Detection coordinates belong to the inference crop; restore original pixels. */
export function exportSubject(result:FrameResult):Rect|undefined {
  const ox=result.inputCrop?.x??0,oy=result.inputCrop?.y??0;
  const points=result.detections.filter(d=>Number.isFinite(d.x)&&Number.isFinite(d.y));
  const boxes:Rect[]=points.map(d=>({x:d.x+ox-1,y:d.y+oy-1,width:2,height:2}));
  const b=result.cube?.box;
  if(b&&b.every(Number.isFinite))boxes.push({x:b[0]+ox,y:b[1]+oy,width:b[2]-b[0],height:b[3]-b[1]});
  return unionBounds(boxes);
}
export function contains(outer:Rect,inner:Rect,epsilon=.001) {
  return outer.x<=inner.x+epsilon&&outer.y<=inner.y+epsilon&&
    outer.x+outer.width+epsilon>=inner.x+inner.width&&outer.y+outer.height+epsilon>=inner.y+inner.height;
}
/** A single fixed crop for the entire clip. Never crop through the cube's
 * padded motion bounds. Uncertain/oversized subjects retain the complete frame. */
export function footageCrop(width:number,height:number,aspect:number,subject?:Rect,fullFrame=false):Rect {
  const full={x:0,y:0,width,height};
  if(fullFrame||!subject)return full;
  const margin=Math.max(12,Math.max(subject.width,subject.height)*.18);
  const protectedRect={x:clamp(subject.x-margin,0,width),y:clamp(subject.y-margin,0,height),
    width:0,height:0};
  protectedRect.width=clamp(subject.x+subject.width+margin,0,width)-protectedRect.x;
  protectedRect.height=clamp(subject.y+subject.height+margin,0,height)-protectedRect.y;
  const w=Math.min(width,height*aspect),h=w/aspect;
  // Place the cube just below the midpoint, leaving breathing room above it.
  const crop={x:clamp(subject.x+subject.width/2-w/2,0,width-w),
    y:clamp(subject.y+subject.height/2-h*.54,0,height-h),width:w,height:h};
  crop.x=clamp(crop.x,Math.max(0,protectedRect.x+protectedRect.width-w),Math.min(width-w,protectedRect.x));
  crop.y=clamp(crop.y,Math.max(0,protectedRect.y+protectedRect.height-h),Math.min(height-h,protectedRect.y));
  return contains(crop,protectedRect)?crop:full;
}
/** Fit the selected crop to its panel. Aspect-matched centered crops fill it;
 * full-frame safety fallbacks remain contained without cutting off the cube. */
export function footagePlacement(crop:Rect,box:Rect):Rect {
  const scale=Math.min(box.width/crop.width,box.height/crop.height);
  const w=crop.width*scale,h=crop.height*scale;
  return {x:box.x+(box.width-w)/2,y:box.y+(box.height-h)/2,width:w,height:h};
}
export interface ExportRange {start:number;end:number;frames:number}
export function exportRange(duration:number):ExportRange {
  if(!Number.isFinite(duration)||duration<=0)throw Error('The original video has no valid duration.');
  return {start:0,end:duration,frames:Math.ceil(duration*EXPORT_FPS-1e-7)};
}
export function rangeTime(range:ExportRange,frame:number) {
  return Math.min(range.end-1e-7,range.start+frame/EXPORT_FPS);
}
/** A fractional final frame preserves the original duration without padding
 * the clip to the next 60fps boundary. */
export function rangeFrameDuration(range:ExportRange,frame:number) {
  return Math.min(1/EXPORT_FPS,range.end-rangeTime(range,frame));
}
