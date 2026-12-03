import turns from '../../../pose-fitter/tables/render-turns.json';
import {buildColorTimeline,stateAtFrame} from './cube-colors';
import type {MoveStep} from './move-search-types';
import {projectedCubeAtFrame} from './projected-cube';
import type {ProjectedCubeFrame} from './projected-cube';
import type {ExportClip} from './video-export-scene';

export type ExportMoveReplay=Pick<ExportClip,'steps'|'timeline'>;

export function formatExportMoves(steps:readonly MoveStep[],fps:number) {
  return steps.filter(step=>step.state_moves.length)
    .map(step=>`${(step.frame_index/fps).toFixed(6)} ${step.state_moves.join(' ')}`).join('\n');
}

export function withEditedExportMoves(clip:ExportClip,scramble:string,draft:string,duration:number):ExportClip {
  const edits=new Map<number,string[]>();
  const lastFrame=Math.ceil(duration*clip.fps)-1;
  for(const [index,line] of draft.split('\n').entries()){
    if(!line.trim())continue;
    const [seconds,...tokens]=line.trim().split(/\s+/);
    const time=Number(seconds);
    const prefix=`Line ${index+1}`;
    if(!/^(?:\d+(?:\.\d*)?|\.\d+)$/.test(seconds)||!(time<duration))
      throw Error(`${prefix} needs a timestamp within the video.`);
    const frame=Math.min(lastFrame,Math.round(time*clip.fps));
    if(!tokens.length)throw Error(`${prefix} needs a move. Delete the line to remove the turn.`);
    const moves=tokens.map(raw=>{
      const move=raw.replace(/[’′]/g,"'").replace(/2'$/,'2');
      if(!Object.hasOwn(turns,move))throw Error(`${prefix} has an unknown cube move "${raw}".`);
      return move;
    });
    edits.set(frame,[...(edits.get(frame)??[]),...moves]);
  }

  const stepsByFrame=new Map(clip.steps.map(step=>[step.frame_index,{...step,state_moves:[] as string[]}]));
  for(const [frame,moves] of edits){
    stepsByFrame.set(frame,{...stepsByFrame.get(frame),frame_index:frame,
      geometry_option_index:stepsByFrame.get(frame)?.geometry_option_index??null,state_moves:moves});
  }
  const steps=[...stepsByFrame.values()].sort((a,b)=>a.frame_index-b.frame_index);
  if(formatExportMoves(steps,clip.fps)===formatExportMoves(clip.steps,clip.fps))return clip;

  const colors=buildColorTimeline(scramble,steps);
  const frames=new Set([...clip.timeline.map(row=>row.frame),...edits.keys()]);
  // Ensure the scrambled state is available before a turn on the first frame.
  const firstTurn=steps.find(step=>step.state_moves.length)?.frame_index;
  if(firstTurn!==undefined&&firstTurn<=clip.timeline[0].frame)frames.add(firstTurn-1);
  const tracked=new Map(clip.timeline.map(row=>[row.frame,row.pose]));
  const timeline=[...frames].sort((a,b)=>a-b).map<ProjectedCubeFrame>(frame=>{
    const pose=tracked.get(frame)??projectedCubeAtFrame(clip.timeline,frame)!;
    // The original partial angles can reflect a different move. Keep the
    // tracked camera pose and let export animate the corrected layer turns.
    return {frame,pose:{...pose,angles:[0,0,0],state:stateAtFrame(colors,frame,true)!}};
  });
  return {...clip,steps,timeline};
}
