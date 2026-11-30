import {layerTransition,multiply} from './cube-motion';
import type {CubePose,Quaternion} from './cube-motion';
import type {ProjectedCubeFrame} from './projected-cube';

/** Same 100ms cubic, interrupted-target animation as ProjectedCube.svelte,
 * sampled independently of the decoded video frames. */
export class ExportCubeAnimation {
  private next=0;
  private time=0;
  private transition:ReturnType<typeof layerTransition>|undefined;
  constructor(private rows:readonly ProjectedCubeFrame[],private fps:number) {}
  sample(timestamp:number):CubePose|undefined {
    while(this.next<this.rows.length&&this.rows[this.next].frame/this.fps<=timestamp+1e-8){
      const row=this.rows[this.next++],time=row.frame/this.fps;
      const current=this.transition?.sample((time-this.time)/.1)??row.pose;
      this.transition=layerTransition(current,row.pose);this.time=time;
    }
    return this.transition?.sample((timestamp-this.time)/.1)??this.rows[0]?.pose;
  }
}
export function withExportView(pose:CubePose|undefined,view:Quaternion):CubePose|undefined {
  return pose?{...pose,rotation:multiply(view,pose.rotation)}:undefined;
}
