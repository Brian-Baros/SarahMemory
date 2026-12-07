import {WorldFixedStep} from './worldFixedStep';
import {WorldSpatialLifecycle, type WorldSpatialLease} from './worldSpatialSnapshot';
import type {ActorGroundPoint} from './avatarEmbodiment';

/** Presentation-only candidate. Callers supply positions and intentions, not authority. */
export class WorldTickScheduler {
  private readonly clock = new WorldFixedStep();
  private readonly spatial = new WorldSpatialLifecycle();
  private busy = false;
  private tick = 0;
  constructor(private readonly maxActors = 1024) {
    if (!Number.isSafeInteger(maxActors) || maxActors < 1 || maxActors > 10000) throw new RangeError('actor budget');
  }
  get tickCount() { return this.tick; }
  get droppedSeconds() { return this.clock.droppedSeconds; }
  reset() { if (this.busy) throw new Error('tick in progress'); this.clock.reset(); this.spatial.invalidate(); }
  advance(dt: number, active: boolean, region: string,
    actors: () => Iterable<readonly [string, ActorGroundPoint]>,
    evaluate: (id: string, point: Readonly<ActorGroundPoint>, lease: WorldSpatialLease, step: number) => void): number {
    if (this.busy) throw new Error('tick in progress');
    this.busy = true;
    try {
      return this.clock.advance(dt, active, step => {
        const entries = new Map<string, Readonly<ActorGroundPoint>>();
        for (const [id, p] of actors()) {
          if (entries.size >= this.maxActors) throw new RangeError('actor budget');
          if (typeof id !== 'string' || !id.trim() || entries.has(id)) throw new Error('invalid or duplicate actor');
          if (!Number.isFinite(p.x) || !Number.isFinite(p.z)) throw new RangeError('point');
          entries.set(id, Object.freeze({x:p.x,z:p.z}));
        }
        const ids = [...entries.keys()].sort();
        this.spatial.runTick(region, ids.map(id => entries.get(id)!), lease => {
          for (const id of ids) evaluate(id, entries.get(id)!, lease, step);
        });
        this.tick++;
      });
    } catch (error) {
      this.clock.reset();
      throw error;
    } finally { this.busy = false; }
  }
}
