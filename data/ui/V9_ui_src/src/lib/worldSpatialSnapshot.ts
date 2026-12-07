import type {ActorGroundPoint} from './avatarEmbodiment';
/** Tick-local broadphase candidate. Rebuild after mutations; never use stale snapshots. */
export class WorldSpatialSnapshot {
  private readonly cells = new Map<string, ActorGroundPoint[]>();
  private readonly all: ActorGroundPoint[] = [];
  constructor(points: Iterable<ActorGroundPoint>, private readonly size=1.2) {
    if (!Number.isFinite(size) || size <= 0) throw new RangeError('cell size');
    for (const p of points) {
      if (!Number.isFinite(p.x) || !Number.isFinite(p.z)) throw new RangeError('point');
      const q=Object.freeze({x:p.x,z:p.z}); this.all.push(q);
      const key=this.key(Math.floor(q.x/size),Math.floor(q.z/size));
      const bucket=this.cells.get(key); if(bucket) bucket.push(q); else this.cells.set(key,[q]);
    }
  }
  private key(x:number,z:number){return `${x}:${z}`;}
  *candidates(from:ActorGroundPoint,toX:number,toZ:number,radius:number):IterableIterator<ActorGroundPoint>{
    if (![from.x,from.z,toX,toZ,radius].every(Number.isFinite)||radius<=0) throw new RangeError('query');
    const a=Math.floor((Math.min(from.x,toX)-radius)/this.size), b=Math.floor((Math.max(from.x,toX)+radius)/this.size);
    const c=Math.floor((Math.min(from.z,toZ)-radius)/this.size), d=Math.floor((Math.max(from.z,toZ)+radius)/this.size);
    if (![a,b,c,d].every(Number.isSafeInteger)||(b-a+1)*(d-c+1)>4096){yield* this.all;return;}
    for(let x=a;x<=b;x++)for(let z=c;z<=d;z++)yield* this.cells.get(this.key(x,z))??[];
  }
}

/** A synchronous, tick-scoped view. Consumers must not retain it across ticks. */
export interface WorldSpatialLease {
  readonly region: string;
  readonly generation: number;
  candidates(region: string, from: ActorGroundPoint, toX: number, toZ: number, radius: number): IterableIterator<ActorGroundPoint>;
}

/** One active snapshot per scheduler. Region changes and cancellation revoke the lease. */
export class WorldSpatialLifecycle {
  private generation = 0;
  private active: object | undefined;
  private busy = false;

  invalidate(): void { this.active = undefined; }

  runTick(region: string, points: Iterable<ActorGroundPoint>, use: (lease: WorldSpatialLease) => void, size = 1.2): void {
    if (this.busy) throw new Error('spatial tick already running');
    if (typeof region !== 'string' || !region.trim()) throw new RangeError('region');
    if (this.generation >= Number.MAX_SAFE_INTEGER) throw new RangeError('generation exhausted');
    this.busy = true;
    const token = {};
    try {
      const snapshot = new WorldSpatialSnapshot(points, size);
      const generation = ++this.generation;
      this.active = token;
      const check = (requested: string) => {
        if (this.active !== token) throw new Error('stale spatial lease');
        if (requested !== region) throw new Error('foreign spatial region');
      };
      const lease: WorldSpatialLease = Object.freeze({
        region, generation,
        candidates(requested: string, from: ActorGroundPoint, toX: number, toZ: number, radius: number) {
          check(requested);
          return (function* () {
            check(requested);
            for (const point of snapshot.candidates(from, toX, toZ, radius)) {
              check(requested);
              yield point;
              check(requested);
            }
          })();
        },
      });
      use(lease);
    } finally {
      this.active = undefined;
      this.busy = false;
    }
  }
}
