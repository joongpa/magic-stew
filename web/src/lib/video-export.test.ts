import assert from 'node:assert/strict';
import test from 'node:test';
import {contains,exportLayout,exportSubject,footageCrop,footagePlacement,unionBounds,exportRange,rangeTime,rangeFrameDuration} from './video-export-layout';
import type {Rect} from './video-export-layout';
import type {FrameResult} from './detector';
import {ExportCubeAnimation,withExportView} from './video-export-motion';
import {buildColorTimeline,stateAtFrame} from './cube-colors';
import {makeCubePose,poseSurfaces,axisAngle,multiply} from './cube-motion';

const intersects=(a:Rect,b:Rect)=>a.x<b.x+b.width&&a.x+a.width>b.x&&a.y<b.y+b.height&&a.y+a.height>b.y;
test('both export formats reserve disjoint footage and analysis areas',()=>{
  for(const format of ['vertical','horizontal'] as const){
    const l=exportLayout(format),panels=[l.footage,l.cube,l.moves,l.chart];
    assert.equal(l.width/l.height,format==='vertical'?9/16:16/9);
    for(const [i,a] of panels.entries()){
      assert.ok(contains({x:0,y:0,width:l.width,height:l.height},a));
      for(const b of panels.slice(i+1))assert.equal(intersects(a,b),false,`${format}: panels overlap`);
    }
  }
});
test('horizontal move strip stays compact and gives the remaining height to footage',()=>{
  const {footage,moves}=exportLayout('horizontal');
  assert.equal(moves.height,exportLayout('vertical').moves.height);
  assert.equal(moves.y-footage.y-footage.height,24);
  assert.equal(moves.y+moves.height,1080-24);
});
test('fixed footage crop retains a moving cube, including edge subjects and wide motion',()=>{
  for(const [width,height] of [[1920,1080],[1080,1920],[640,480]]){
    for(const format of ['vertical','horizontal'] as const){
      const footage=exportLayout(format).footage,aspect=footage.width/footage.height;
      for(const subject of [{x:0,y:0,width:width*.2,height:height*.3},
        {x:width*.8,y:height*.75,width:width*.2,height:height*.25},
        {x:width*.1,y:height*.1,width:width*.8,height:height*.8}]){
        const crop=footageCrop(width,height,aspect,subject);
        assert.ok(contains(crop,subject),JSON.stringify({width,height,subject,crop}));
        assert.ok(contains({x:0,y:0,width,height},crop));
      }
    }
  }
  const motion=unionBounds([{x:10,y:400,width:100,height:100},{x:1700,y:700,width:200,height:200}])!;
  assert.ok(contains(footageCrop(1920,1080,1080/846,motion),motion));
  assert.deepEqual(footageCrop(1920,1080,1,undefined),{x:0,y:0,width:1920,height:1080});
});
test('export restores detection-crop coordinates before framing original footage',()=>{
  const result={inputCrop:{x:300,y:500},cube:{box:[10,20,110,120]},detections:[{x:50,y:60}]} as FrameResult;
  assert.deepEqual(exportSubject(result),{x:310,y:520,width:100,height:100});
});
test('centered crops scale to fill the footage panel in both layouts',()=>{
  for(const [width,height] of [[1920,1080],[1080,1920],[640,480]]){
    for(const format of ['vertical','horizontal'] as const){
      const box=exportLayout(format).footage;
      const crop=footageCrop(width,height,box.width/box.height,{x:width*.4,y:height*.4,width:width*.1,height:height*.1});
      const placed=footagePlacement(crop,box);
      for(const key of ['x','y','width','height'] as const)assert.ok(Math.abs(placed[key]-box[key])<1e-8);
      const full=footagePlacement({x:0,y:0,width,height},box);
      assert.ok(contains(box,full));
      assert.ok(Math.abs(full.width/width-full.height/height)<1e-10);
    }
  }
});
test('full-speed export retains the complete original duration, including a partial final frame',()=>{
  const range=exportRange(8);
  assert.deepEqual(range,{start:0,end:8,frames:480});
  assert.equal(rangeTime(range,120),2);
  assert.equal(rangeTime(range,0),0);
  assert.ok(rangeTime(range,479)<8);
  assert.throws(()=>exportRange(0));
  assert.throws(()=>exportRange(Infinity));
  const fractional=exportRange(2.005);
  assert.equal(fractional.frames,121);
  const sum=Array.from({length:fractional.frames},(_,i)=>rangeFrameDuration(fractional,i)).reduce((a,b)=>a+b,0);
  assert.ok(Math.abs(sum-2.005)<1e-10);
  assert.ok(Math.abs(rangeFrameDuration(fractional,120)-.005)<1e-10);
});
test('webapp layer animation continues between held footage frames and reaches the correct sticker state',()=>{
  const colors=buildColorTimeline('',[{frame_index:1,state_moves:['R']}]);
  const before=stateAtFrame(colors,0,true)!,after=stateAtFrame(colors,1,true)!;
  const a=makeCubePose({axis:0,params:[.2,.3,.1],angles:[0,0,0]},before)!;
  const b=makeCubePose({axis:0,params:[.2,.3,.1],angles:[0,0,0]},after)!;
  const animation=new ExportCubeAnimation([{frame:0,pose:a},{frame:1,pose:b}],30);
  const samples=Array.from({length:10},(_,i)=>animation.sample(i/60)!);
  const surface=(i:number)=>poseSurfaces(samples[i]).flatMap(face=>face.points.flat());
  assert.notDeepEqual(surface(3),surface(4));
  assert.deepEqual(samples.at(-1)?.state.colors,after.colors);
});
test('export carries the viewer orientation through the whole mesh without recoloring',()=>{
  const state=stateAtFrame(buildColorTimeline('',[]),0,true)!;
  const pose=makeCubePose({axis:0,params:[.3,-.8,.5],angles:[0,0,25]},state)!;
  const view=axisAngle([.4,-.7,.2]);
  const viewed=withExportView(pose,view)!;
  assert.equal(viewed.state,state);
  assert.equal(viewed.angles,pose.angles);
  assert.deepEqual(viewed.rotation,multiply(view,pose.rotation));
});
