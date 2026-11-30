import type {SavedVideoResult} from './video-result-cache';
import type {MoveStep} from './move-search-types';
import type {ProjectedCubeFrame} from './projected-cube';
import {projectedCubeAtFrame} from './projected-cube';
import type {CubePose,Quaternion} from './cube-motion';
import {CubeRenderer} from './cube-renderer';
import {displayMoveTokens,reorientedMoveTimeline} from './cube-orientation';
import {turnEvents,tpsCurve,gaussianTpsAt,committedTurnSpan} from './tps';
import {withExportView} from './video-export-motion';
import {exportLayout,exportSubject,unionBounds,footageCrop,footagePlacement} from './video-export-layout';
import type {ExportFormat,Rect} from './video-export-layout';

export interface ExportClip {file:File;name:string;rows:readonly SavedVideoResult[];timeline:readonly ProjectedCubeFrame[];
  steps:readonly MoveStep[];fps:number;duration:number;view:Quaternion}
export interface ExportOptions {format:ExportFormat;framing:'auto'|'full'}
export const DEFAULT_EXPORT_OPTIONS:ExportOptions={format:'vertical',framing:'auto'};
const theme={background:'#0b1219',card:'#121e28',border:'#293e4b',primary:'#f2f6f8',secondary:'#b3c4d0',mint:'#77ead3',muted:'#8399aa',grid:'#314654'};
const font=(size:number,bold=false)=>`${bold?700:500} ${size}px system-ui, sans-serif`;
function round(ctx:CanvasRenderingContext2D,r:Rect,fill:string,radius=20){ctx.beginPath();ctx.roundRect(r.x,r.y,r.width,r.height,radius);ctx.fillStyle=fill;ctx.fill();}
function text(ctx:CanvasRenderingContext2D,value:string,x:number,y:number,size:number,color=theme.primary,bold=false,align:CanvasTextAlign='left'){
  ctx.font=font(size,bold);ctx.fillStyle=color;ctx.textAlign=align;ctx.textBaseline='middle';ctx.fillText(value,x,y);
}
function drawImage(ctx:CanvasRenderingContext2D,image:HTMLCanvasElement|OffscreenCanvas,crop:Rect,box:Rect){
  const placed=footagePlacement(crop,box);
  ctx.save();ctx.beginPath();ctx.roundRect(box.x,box.y,box.width,box.height,12);ctx.clip();
  ctx.drawImage(image,crop.x,crop.y,crop.width,crop.height,placed.x,placed.y,placed.width,placed.height);ctx.restore();
}

export class ExportScene {
  readonly layout;
  readonly events;
  readonly view:Quaternion;
  private cubeCanvas=document.createElement('canvas');
  private renderer:CubeRenderer;
  private subject;
  private tokens;
  private curve;
  private firstTurn:number;
  private lastTurn:number;
  private span:number|undefined;
  constructor(readonly clip:ExportClip,readonly options:ExportOptions){
    this.layout=exportLayout(options.format);this.events=turnEvents(clip.steps,clip.fps);
    const timedSteps=clip.steps.filter(step=>turnEvents([step],clip.fps).length);
    this.firstTurn=timedSteps.length?Math.min(...timedSteps.map(step=>step.frame_index/clip.fps)):0;
    this.lastTurn=Math.max(this.firstTurn,...timedSteps.map(step=>step.frame_index/clip.fps));
    this.span=committedTurnSpan(clip.steps,clip.fps);
    this.curve=tpsCurve(this.events,this.firstTurn,this.lastTurn>this.firstTurn?this.lastTurn:Math.max(clip.duration,this.firstTurn+1));
    this.view=[...clip.view];
    this.tokens=displayMoveTokens(reorientedMoveTimeline(clip.timeline,clip.steps,this.view,{fps:clip.fps})).filter(t=>!t.rotation);
    this.subject=unionBounds(clip.rows.flatMap(row=>{const b=exportSubject(row.result);return b?[b]:[];}));
    this.cubeCanvas.width=1024;this.cubeCanvas.height=1024;
    this.renderer=new CubeRenderer(this.cubeCanvas);
  }
  draw(canvas:HTMLCanvasElement,image:HTMLCanvasElement|OffscreenCanvas,time:number,pose?:CubePose){
    const l=this.layout;
    if(canvas.width!==l.width)canvas.width=l.width;if(canvas.height!==l.height)canvas.height=l.height;
    const ctx=canvas.getContext('2d')!;ctx.fillStyle=theme.background;ctx.fillRect(0,0,l.width,l.height);
    // Solve detections choose one framing for the entire source timeline;
    // a missing detection at this timestamp must never switch to full frame.
    const base=footageCrop(image.width,image.height,l.footage.width/l.footage.height,this.subject,this.options.framing==='full');
    drawImage(ctx,image,base,l.footage);
    ctx.save();
    for(const box of [l.cube,l.moves,l.chart]){
      round(ctx,box,theme.card);ctx.strokeStyle=theme.border;ctx.lineWidth=2;ctx.stroke();
    }
    const panel=(box:Rect,label:string)=>{
      text(ctx,label,box.x+20,box.y+25,20,theme.secondary);
      const size=Math.min(box.width-40,box.height-60);
      return {x:box.x+(box.width-size)/2,y:box.y+46+(box.height-60-size)/2,width:size,height:size};
    };
    const cube=panel(l.cube,'PROJECTED CUBE');
    round(ctx,cube,'#1c211d',12);
    const shown=withExportView(pose??projectedCubeAtFrame(this.clip.timeline,time*this.clip.fps),this.view);
    this.renderer.draw(shown);
    // Enlarge the fixed-camera webapp viewport; retain a fixed scale all clip.
    ctx.save();ctx.beginPath();ctx.roundRect(cube.x,cube.y,cube.width,cube.height,12);ctx.clip();
    // A unit cube's bounding sphere projects inside +/-0.666 at distance 4.
    // This fixed scale leaves a margin even during arbitrary partial turns.
    const scale=1.32;ctx.drawImage(this.cubeCanvas,cube.x-cube.width*(scale-1)/2,cube.y-cube.height*(scale-1)/2,cube.width*scale,cube.height*scale);ctx.restore();
    this.drawMoves(ctx,l.moves,time);
    this.drawChart(ctx,l.chart,time);
    ctx.restore();
  }
  private drawMoves(ctx:CanvasRenderingContext2D,box:Rect,time:number){
    let active=-1;for(let i=0;i<this.tokens.length;i++)if(this.tokens[i].frame/this.clip.fps<=time)active=i;
    text(ctx,'MOVES',box.x+24,box.y+28,22,theme.secondary);
    text(ctx,`${active+1} / ${this.tokens.length}`,box.x+box.width/2,box.y+28,22,theme.secondary,false,'center');
    const count=11,first=Math.floor(Math.max(0,active)/count)*count,pitch=(box.width-48)/count,y=box.y+box.height*.64;
    for(const [col,token] of this.tokens.slice(first,first+count).entries()){
      const x=box.x+24+(col+.5)*pitch,index=first+col;
      if(index===active)round(ctx,{x:x-pitch*.44,y:y-32,width:pitch*.88,height:64},theme.mint,12);
      text(ctx,token.move.replaceAll("'",'′'),x,y,Math.min(44,pitch*.48),index===active?'#102720':index<active?theme.muted:theme.primary,true,'center');
    }
  }
  private drawChart(ctx:CanvasRenderingContext2D,box:Rect,time:number){
    const solved=time>=this.lastTurn+.45&&this.span!==undefined,average=this.span===undefined?0:this.events.length/this.span;
    text(ctx,'Turn rate',box.x+24,box.y+34,32,theme.primary,true);
    const value=time<this.firstTurn||!this.events.length?'—':(solved?average:gaussianTpsAt(this.events,time)).toFixed(1);
    text(ctx,`${value} ${solved?'AVG TPS':'TPS'}`,box.x+box.width-24,box.y+34,32,solved?theme.mint:theme.primary,true,'right');
    text(ctx,solved?`${this.events.length} moves · ${this.span!.toFixed(2)} s turn span`:'Gaussian · 0.20 s SD',box.x+24,box.y+73,20,theme.secondary);
    const plot={x:box.x+70,y:box.y+112,width:box.width-104,height:box.height-188};
    const maximum=Math.max(5,Math.ceil(Math.max(...this.curve.map(p=>p.tps))/5)*5);
    const extent=Math.max(.1,(this.curve.at(-1)?.timestamp??this.lastTurn)-this.firstTurn);
    const x=(t:number)=>plot.x+(t-this.firstTurn)/extent*plot.width,y=(v:number)=>plot.y+plot.height*(1-v/maximum);
    ctx.lineWidth=1.5;ctx.strokeStyle=theme.grid;
    for(let tick=0;tick<=maximum;tick+=5){ctx.beginPath();ctx.moveTo(plot.x,y(tick));ctx.lineTo(plot.x+plot.width,y(tick));ctx.stroke();text(ctx,String(tick),plot.x-14,y(tick),19,theme.secondary,false,'right');}
    for(let i=0;i<=4;i++)text(ctx,(extent*i/4).toFixed(1),plot.x+plot.width*i/4,plot.y+plot.height+24,19,theme.secondary,false,'center');
    const trace=(until:number,color:string)=>{ctx.beginPath();let n=0;for(const p of this.curve){if(p.timestamp>until)break;if(n++)ctx.lineTo(x(p.timestamp),y(p.tps));else ctx.moveTo(x(p.timestamp),y(p.tps));}ctx.strokeStyle=color;ctx.lineWidth=4;ctx.lineJoin='round';ctx.stroke();};
    trace(Infinity,'#557e89');trace(time,theme.mint);
    if(solved){ctx.beginPath();ctx.moveTo(plot.x,y(average));ctx.lineTo(plot.x+plot.width,y(average));ctx.strokeStyle=theme.mint;ctx.lineWidth=3;ctx.stroke();}
    else if(time>=this.firstTurn){const t=Math.min(time,this.lastTurn);ctx.beginPath();ctx.moveTo(x(t),plot.y);ctx.lineTo(x(t),plot.y+plot.height);ctx.strokeStyle=theme.mint;ctx.lineWidth=2;ctx.stroke();}
    text(ctx,'Time from first turn (s)',box.x+box.width/2,box.y+box.height-24,20,theme.secondary,false,'center');
  }
  dispose(){this.renderer.dispose();}
}
