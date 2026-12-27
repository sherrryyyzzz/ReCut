'use strict';

// Positions and corrections are in normalized source coordinates. Keep these
// calculations consistent with algorithms/optimization/mosaic.py, even when
// the preview is scaled down or letterboxed.
const maskMotion=(()=>{
  const round=x=>Math.round(x*1e6)/1e6;
  const limit=(v,max)=>Math.min(Math.max(0,max),Math.max(0,v));
  const full=row=>row[3]===1&&row[4]===1;
  function bracket(path,t){
    let a=0,b=path.length-1;
    while(b-a>1){
      const m=(a+b)>>1;
      if(path[m][0]<t)a=m;else b=m;
    }
    if(path[a][0]>=t)b=a;
    else if(path[b][0]<=t)a=b;
    return [path[a],path[b]];
  }
  function at(path,t){
    const [a,b]=bracket(path,t);
    if(a===b)return [t,...a.slice(1)];
    const u=(t-a[0])/(b[0]-a[0]);
    return [t,...a.slice(1).map((v,i)=>v+u*(b[i+1]-v))];
  }
  function protectedAt(path,t){
    return bracket(path,round(t)).some(full);
  }
  function resize(path,percent){
    if(percent===100)return path;
    const d=(percent-100)/200;
    return path.map(([t,x,y,w,h])=>{
      if(w===1&&h===1)return [t,x,y,w,h];
      const left=Math.max(0,x-d*w),top=Math.max(0,y-d*h);
      return [t,round(left),round(top),round(Math.min(1,x+w*(1+d))-left),round(Math.min(1,y+h*(1+d))-top)];
    });
  }
  function move(path,points){
    if(!points?.length)return path;
    const rows=new Map(path.map(row=>[row[0],row]));
    for(const [t] of points){
      if(!rows.has(t)&&!protectedAt(path,t))rows.set(t,at(path,t));
    }
    return [...rows.values()].sort((a,b)=>a[0]-b[0]).map(row=>{
      if(full(row))return row;
      const [t,x,y,w,h]=row,[,dx,dy]=at(points,t);
      return [t,round(limit(x+dx,1-w)),round(limit(y+dy,1-h)),round(w),round(h)];
    });
  }
  // Consecutive drags or arrow-key nudges on one displayed frame replace
  // its point. Work from the unclamped trajectory to avoid accumulating drift.
  function translate(base,shown,dx,dy){
    const [,x,y,w,h]=base;
    return [round(limit(shown[1]+dx,1-w)-x),round(limit(shown[2]+dy,1-h)-y)];
  }
  function findPoint(points,t){
    return points.findIndex(([stamp])=>Math.abs(stamp-t)<.01);
  }
  function setPoint(points,t,dx,dy){
    const copy=points.slice(),i=findPoint(points,t);
    if(i>=0)copy[i]=[copy[i][0],dx,dy];
    else copy.push([round(t),dx,dy]);
    return copy.sort((a,b)=>a[0]-b[0]);
  }
  function replaceSuffix(path,tail){
    const t=tail[0][0];
    if(!t)return tail;
    // Keep the old interpolation right up to the last microsecond before
    // the cut. Keep the original points intact for undo and later edits.
    const before=round(t-.000001);
    return path.filter(row=>row[0]<before).concat([at(path,before)],tail);
  }
  function widthAt(profile,t){
    const stamp=round(t);
    for(let i=profile.length-1;i>0;i--)if(profile[i][0]<=stamp)return profile[i][1];
    return profile[0][1];
  }
  const widest=path=>path.reduce((m,r)=>Math.max(m,r[3]),0);
  // Intervals are half open on the shot clock. The first return frame
  // is covered, even if the preview skips several intermediate frames.
  function awayAt(ranges,t){
    if(!ranges?.length)return;
    const stamp=round(t);
    let lo=0,hi=ranges.length;
    while(lo<hi){
      const mid=(lo+hi)>>1;
      if(ranges[mid][1]<=stamp)lo=mid+1;else hi=mid;
    }
    const range=ranges[lo];
    if(range&&range[0]<=stamp&&stamp<range[1])return range;
  }
  function compose(path,size,points,segments=[],absent=[],resumed=[]){
    let raw=path,base=resize(raw,size),shown=move(base,points),widths=[];
    const initial=widest(shown);
    for(const part of segments){
      const scaled=resize(part.path,part.size??100),tail=move(scaled,part.points);
      raw=replaceSuffix(raw,part.path);
      base=replaceSuffix(base,scaled);
      shown=replaceSuffix(shown,tail);
      absent=absent.filter(([a])=>a<part.start).map(([a,b])=>[a,Math.min(b,part.start)])
        .concat(part.absent||[]);
      resumed=resumed.filter(t=>t<part.start).concat(part.resumed||[]);
      widths=widths.filter(([t])=>t<part.start);
      const width=widest(tail.filter(r=>!full(r)))||1;
      let previous;
      for(const row of tail){
        const value=full(row)?1:width;
        if(value!==previous)widths.push([row[0],value]);
        previous=value;
      }
    }
    return {raw,base,shown,initial,widths,absent,resumed};
  }
  return {round,at,protectedAt,resize,move,translate,findPoint,setPoint,compose,widthAt,awayAt};
})();
